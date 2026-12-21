"""Optional LLM layer for plain-language summaries, cancellation tips, and ambiguous merchant labels.

Keeps core detection 100% rule-based and offline. Only aggregated subscription
findings (never raw bank statements or transaction dates) are sent to Gemini
when the user explicitly requests an AI summary.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterable

from detector import SubscriptionFinding

try:
    from google import genai
except ImportError:  # pragma: no cover - allows offline use without google-genai
    genai = None  # type: ignore[assignment]

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc)
    return "503" in msg or "429" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg


def _call_gemini(prompt: str, api_key: str, model: str, retries: int = 2) -> str:
    """Call Gemini with short retry backoff on transient 503/429 demand spikes."""
    client = genai.Client(api_key=api_key)
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text = (response.text or "").strip()
            if not text:
                raise ValueError("Empty response from Gemini API.")
            return text
        except Exception as exc:
            last_exc = exc
            if attempt < retries and _is_transient_error(exc):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def build_summary_payload(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
) -> dict[str, object]:
    """Build a minimal, privacy-safe payload with no raw transactions or dates."""
    items = []
    for f in findings:
        item: dict[str, object] = {
            "merchant": f.merchant,
            "cycle": f.cycle,
            "latest_amount": f.latest_amount,
            "yearly_cost": f.yearly_cost,
            "price_hike": f.price_hike,
            "forgotten_trial": f.forgotten_trial,
        }
        if f.price_hike and f.old_price is not None and f.new_price is not None:
            item["old_price"] = f.old_price
            item["new_price"] = f.new_price
        items.append(item)

    return {
        "subscription_count": summary["subscription_count"],
        "monthly_cost": summary["monthly_cost"],
        "yearly_cost": summary["yearly_cost"],
        "price_hike_count": summary["price_hike_count"],
        "trial_count": summary["trial_count"],
        "subscriptions": items,
    }


def build_offline_summary(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
) -> str:
    """Deterministic plain-language summary used when no API key is configured."""
    if not findings:
        return "No recurring subscriptions were detected."

    top = findings[0]
    parts = [
        f"You have **{summary['subscription_count']} recurring subscriptions** "
        f"costing **${summary['monthly_cost']:,.2f}/month** "
        f"(**${summary['yearly_cost']:,.2f}/year**). "
        f"Your largest recurring expense is **{top.merchant}** at **${top.yearly_cost:,.2f}/year**."
    ]

    hikes = [f for f in findings if f.price_hike and f.old_price is not None and f.new_price is not None]
    if hikes:
        hike_list = ", ".join(f"{f.merchant} (${f.old_price:.2f} → ${f.new_price:.2f})" for f in hikes)
        parts.append(f"**Price hikes to review:** {hike_list}.")

    trials = [f for f in findings if f.forgotten_trial]
    if trials:
        trial_list = ", ".join(f"{f.merchant} (${f.latest_amount:.2f}/{f.cycle})" for f in trials)
        parts.append(f"**Likely forgotten trials:** {trial_list}—check whether you still use these before the next renewal.")

    return "\n\n".join(parts)


def generate_summary_and_tips(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[str, bool, str | None]:
    """Generate a plain-language spending summary and cancellation tips via Gemini.

    Returns:
        (markdown_text, used_llm, warning_message)
        Falls back gracefully to build_offline_summary() if no key or SDK is available,
        or if the API request fails.
    """
    if not findings:
        return "No recurring subscriptions were detected.", False, None

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return (
            build_offline_summary(findings, summary),
            False,
            "No GEMINI_API_KEY configured—showing offline rule-based summary.",
        )

    if genai is None:
        return (
            build_offline_summary(findings, summary),
            False,
            "google-genai is not installed—showing offline rule-based summary.",
        )

    payload = build_summary_payload(findings, summary)
    prompt = (
        "You are a concise personal finance assistant helping a user audit recurring subscriptions.\n"
        "Using ONLY the JSON summary below (do not invent prices, dates, or merchants):\n"
        "1. Write a 2-3 sentence plain-language summary of their recurring spend, calling out any price hikes and likely forgotten trials.\n"
        "2. Give 3 short, practical cancellation or downgrade tips focused on the flagged or highest-cost subscriptions "
        "(e.g., where to cancel, checking for annual/lower tiers, or pausing).\n"
        "Keep the total response under 180 words in clean Markdown.\n\n"
        f"Data:\n{json.dumps(payload, indent=2)}"
    )

    try:
        text = _call_gemini(prompt, resolved_key, model=model)
        return text, True, None
    except Exception as exc:
        return (
            build_offline_summary(findings, summary),
            False,
            f"Could not reach Gemini API ({exc})—showing offline rule-based summary.",
        )


def label_ambiguous_merchants(
    raw_names: Iterable[str],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, str]:
    """Optional helper to map cryptic bank descriptors to clean brand names.

    Returns an empty dict safely if no API key is set or if the call fails.
    """
    unique_names = sorted({str(n).strip() for n in raw_names if str(n).strip()})
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not unique_names or not resolved_key or genai is None:
        return {}

    prompt = (
        "Map each cryptic bank-statement merchant descriptor to a clean brand name. "
        "Return ONLY valid JSON mapping each input string to a short brand name.\n"
        f"Descriptors: {json.dumps(unique_names)}"
    )
    try:
        raw_text = _call_gemini(prompt, resolved_key, model=model)
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").lstrip("json").strip()
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return {str(k): str(v).strip() for k, v in parsed.items() if str(v).strip()}
    except Exception:
        return {}
    return {}