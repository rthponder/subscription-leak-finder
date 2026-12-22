"""Optional LLM layer for plain-language summaries, cancellation tips,
ambiguous merchant labels, and semantic category overlap / bundle optimization.

Keeps core detection 100% rule-based and offline. Only aggregated subscription
findings (never raw bank statements or transaction dates) are sent to Gemini
when the user explicitly requests AI analysis. All dollar totals and savings
are computed deterministically in Python so the LLM never hallucinates math.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Any, Iterable

from detector import SubscriptionFinding

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - allows offline use without google-genai
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

DEFAULT_MODEL = "gemini-3.5-flash-lite"

VALID_CATEGORIES = (
    "cloud_storage",
    "streaming_video",
    "music",
    "news",
    "ai_tools",
    "creative_tools",
    "productivity",
    "fitness",
    "cloud_infra",
    "other",
)

# Deterministic offline fallback taxonomy for common subscription brands
_OFFLINE_CATEGORY_RULES: list[tuple[tuple[str, ...], str]] = [
    (("dropbox", "icloud", "google one", "onedrive", "box", "backblaze"), "cloud_storage"),
    (("netflix", "hulu", "disney", "amazon prime", "max", "apple tv", "peacock", "paramount"), "streaming_video"),
    (("spotify", "apple music", "youtube music", "tidal", "audible", "pandora"), "music"),
    (("nyt", "wsj", "washington post", "economist", "bloomberg", "substack", "medium"), "news"),
    (("openai", "chatgpt", "claude", "anthropic", "perplexity", "copilot", "cursor", "midjourney"), "ai_tools"),
    (("adobe", "figma", "canva", "sketch", "framer"), "creative_tools"),
    (("notion", "linear", "slack", "zoom", "1password", "evernote", "todoist", "github"), "productivity"),
    (("peloton", "strava", "whoop", "classpass", "gym", "equinox"), "fitness"),
    (("aws", "gcp", "azure", "vercel", "heroku", "digitalocean", "cloudflare"), "cloud_infra"),
]


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc)
    return "503" in msg or "429" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg


def _call_gemini(
    prompt: str,
    api_key: str,
    model: str,
    *,
    retries: int = 2,
    json_mode: bool = False,
) -> str:
    """Call Gemini with short retry backoff on transient 503/429 demand spikes."""
    client = genai.Client(api_key=api_key)
    config = None
    if json_mode and genai_types is not None:
        config = genai_types.GenerateContentConfig(response_mime_type="application/json")

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            kwargs: dict[str, Any] = {"model": model, "contents": prompt}
            if config is not None:
                kwargs["config"] = config
            response = client.models.generate_content(**kwargs)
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


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    return cleaned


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


def _offline_classify_merchant(merchant: str) -> str:
    lower = merchant.lower()
    for keywords, category in _OFFLINE_CATEGORY_RULES:
        if any(kw in lower for kw in keywords):
            return category
    return "other"


def _finalize_overlap_result(
    findings: list[SubscriptionFinding],
    merchant_categories: dict[str, str],
    recommendations_by_cat: dict[str, str],
) -> dict[str, Any]:
    """Deterministically compute category totals, overlaps, and consolidation savings."""
    classified: list[dict[str, Any]] = []
    by_category: dict[str, list[SubscriptionFinding]] = defaultdict(list)

    for f in findings:
        raw_cat = merchant_categories.get(f.merchant, "").strip().lower()
        cat = raw_cat if raw_cat in VALID_CATEGORIES else _offline_classify_merchant(f.merchant)
        classified.append(
            {
                "merchant": f.merchant,
                "category": cat,
                "cycle": f.cycle,
                "yearly_cost": f.yearly_cost,
            }
        )
        by_category[cat].append(f)

    category_totals = [
        {
            "category": cat,
            "label": cat.replace("_", " ").title(),
            "count": len(items),
            "yearly_cost": round(sum(i.yearly_cost for i in items), 2),
        }
        for cat, items in sorted(
            by_category.items(),
            key=lambda kv: -sum(i.yearly_cost for i in kv[1]),
        )
    ]

    overlaps: list[dict[str, Any]] = []
    for cat, items in by_category.items():
        if cat == "other" or len(items) < 2:
            continue
        sorted_items = sorted(items, key=lambda i: -i.yearly_cost)
        combined = round(sum(i.yearly_cost for i in sorted_items), 2)
        # Conservative consolidation savings: keep the primary (highest-cost) service, drop redundant ones
        est_savings = round(combined - sorted_items[0].yearly_cost, 2)
        default_rec = (
            f"You pay for {len(sorted_items)} {cat.replace('_', ' ')} services "
            f"({', '.join(i.merchant for i in sorted_items)}). Consolidating into a single "
            f"plan or annual tier could save ~${est_savings:,.2f}/year."
        )
        overlaps.append(
            {
                "category": cat,
                "label": cat.replace("_", " ").title(),
                "merchants": [i.merchant for i in sorted_items],
                "combined_yearly_cost": combined,
                "estimated_savings": est_savings,
                "recommendation": recommendations_by_cat.get(cat, "").strip() or default_rec,
            }
        )

    overlaps.sort(key=lambda o: -o["estimated_savings"])
    total_savings = round(sum(o["estimated_savings"] for o in overlaps), 2)

    return {
        "classified": classified,
        "category_totals": category_totals,
        "overlaps": overlaps,
        "total_consolidation_savings": total_savings,
    }


def build_offline_overlap_analysis(findings: list[SubscriptionFinding]) -> dict[str, Any]:
    """Deterministic offline category classification and overlap calculation."""
    cats = {f.merchant: _offline_classify_merchant(f.merchant) for f in findings}
    return _finalize_overlap_result(findings, cats, {})


def analyze_category_overlaps(
    findings: list[SubscriptionFinding],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[dict[str, Any], bool, str | None]:
    """Classify subscriptions via Gemini structured JSON and compute bundle/overlap savings.

    All dollar totals and savings are recomputed deterministically in Python so
    the LLM only supplies semantic categories and concise consolidation advice.

    Returns:
        (analysis_dict, used_llm, warning_message)
    """
    if not findings:
        return (
            {
                "classified": [],
                "category_totals": [],
                "overlaps": [],
                "total_consolidation_savings": 0.0,
            },
            False,
            None,
        )

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return (
            build_offline_overlap_analysis(findings),
            False,
            "No GEMINI_API_KEY configured—showing offline category overlap analysis.",
        )

    if genai is None:
        return (
            build_offline_overlap_analysis(findings),
            False,
            "google-genai is not installed—showing offline category overlap analysis.",
        )

    items_payload = [
        {"merchant": f.merchant, "cycle": f.cycle, "yearly_cost": f.yearly_cost}
        for f in findings
    ]
    prompt = (
        "Classify each subscription into exactly one category from this allowed list:\n"
        f"{json.dumps(list(VALID_CATEGORIES))}\n\n"
        "Then, for every category (other than 'other') that has 2 or more overlapping subscriptions, "
        "write a 1-sentence practical consolidation or bundle-switching tip.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "categories": {"<merchant>": "<allowed_category>"},\n'
        '  "recommendations": {"<allowed_category>": "<1-sentence consolidation or bundle tip>"}\n'
        "}\n\n"
        f"Subscriptions:\n{json.dumps(items_payload, indent=2)}"
    )

    try:
        raw_text = _call_gemini(prompt, resolved_key, model=model, json_mode=True)
        parsed = json.loads(_strip_json_fences(raw_text))
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from Gemini.")
        raw_cats = parsed.get("categories", {})
        raw_recs = parsed.get("recommendations", {})
        if not isinstance(raw_cats, dict):
            raw_cats = {}
        if not isinstance(raw_recs, dict):
            raw_recs = {}

        result = _finalize_overlap_result(
            findings,
            {str(k): str(v) for k, v in raw_cats.items()},
            {str(k).strip().lower(): str(v) for k, v in raw_recs.items()},
        )
        return result, True, None
    except Exception as exc:
        return (
            build_offline_overlap_analysis(findings),
            False,
            f"Could not reach Gemini API ({exc})—showing offline category overlap analysis.",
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
        raw_text = _call_gemini(prompt, resolved_key, model=model, json_mode=True)
        parsed = json.loads(_strip_json_fences(raw_text))
        if isinstance(parsed, dict):
            return {str(k): str(v).strip() for k, v in parsed.items() if str(v).strip()}
    except Exception:
        return {}
    return {}