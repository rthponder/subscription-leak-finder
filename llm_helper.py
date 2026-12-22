"""Optional LLM layer for plain-language summaries, cancellation tips,
semantic category overlap optimization, and tool-calling Financial Q&A Copilot.

Keeps core detection 100% rule-based and offline. Only aggregated subscription
findings (never raw bank statements or transaction dates) are exposed to Gemini
when the user explicitly triggers AI features. All dollar totals, savings, and
multi-year projections are computed deterministically in Python tools so the LLM
never hallucinates math.
"""

from __future__ import annotations

import json
import os
import re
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
    config: Any = None,
) -> str:
    """Call Gemini with short retry backoff on transient 503/429 demand spikes."""
    client = genai.Client(api_key=api_key)
    resolved_config = config
    if resolved_config is None and json_mode and genai_types is not None:
        resolved_config = genai_types.GenerateContentConfig(response_mime_type="application/json")

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            kwargs: dict[str, Any] = {"model": model, "contents": prompt}
            if resolved_config is not None:
                kwargs["config"] = resolved_config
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
    *,
    currency_code: str = "USD",
    currency_symbol: str = "$",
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
        "currency": currency_code,
        "currency_symbol": currency_symbol,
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
    *,
    currency_symbol: str = "$",
) -> str:
    """Deterministic plain-language summary used when no API key is configured."""
    if not findings:
        return "No recurring subscriptions were detected."

    top = findings[0]
    parts = [
        f"You have **{summary['subscription_count']} recurring subscriptions** "
        f"costing **{currency_symbol}{summary['monthly_cost']:,.2f}/month** "
        f"(**{currency_symbol}{summary['yearly_cost']:,.2f}/year**). "
        f"Your largest recurring expense is **{top.merchant}** at **{currency_symbol}{top.yearly_cost:,.2f}/year**."
    ]

    hikes = [f for f in findings if f.price_hike and f.old_price is not None and f.new_price is not None]
    if hikes:
        hike_list = ", ".join(f"{f.merchant} ({currency_symbol}{f.old_price:.2f} → {currency_symbol}{f.new_price:.2f})" for f in hikes)
        parts.append(f"**Price hikes to review:** {hike_list}.")

    trials = [f for f in findings if f.forgotten_trial]
    if trials:
        trial_list = ", ".join(f"{f.merchant} ({currency_symbol}{f.latest_amount:.2f}/{f.cycle})" for f in trials)
        parts.append(f"**Likely forgotten trials:** {trial_list}—check whether you still use these before the next renewal.")

    return "\n\n".join(parts)


def generate_summary_and_tips(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    currency_code: str = "USD",
    currency_symbol: str = "$",
) -> tuple[str, bool, str | None]:
    """Generate a plain-language spending summary and cancellation tips via Gemini."""
    if not findings:
        return "No recurring subscriptions were detected.", False, None

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        return (
            build_offline_summary(findings, summary, currency_symbol=currency_symbol),
            False,
            "No GEMINI_API_KEY configured—showing offline rule-based summary.",
        )

    if genai is None:
        return (
            build_offline_summary(findings, summary, currency_symbol=currency_symbol),
            False,
            "google-genai is not installed—showing offline rule-based summary.",
        )

    payload = build_summary_payload(findings, summary, currency_code=currency_code, currency_symbol=currency_symbol)
    prompt = (
        "You are a concise personal finance assistant helping a user audit recurring subscriptions.\n"
        "Using ONLY the JSON summary below (do not invent prices, dates, or merchants):\n"
        "1. Write a 2-3 sentence plain-language summary of their recurring spend, calling out any price hikes and likely forgotten trials.\n"
        "2. Give 3 short, practical cancellation or downgrade tips focused on the flagged or highest-cost subscriptions "
        "(e.g., where to cancel, checking for annual/lower tiers, or pausing).\n"
        "Format all monetary amounts using " + currency_symbol + " (" + currency_code + "). Keep the total response under 180 words in clean Markdown.\n\n"
        f"Data:\n{json.dumps(payload, indent=2)}"
    )

    try:
        text = _call_gemini(prompt, resolved_key, model=model)
        return text, True, None
    except Exception as exc:
        return (
            build_offline_summary(findings, summary, currency_symbol=currency_symbol),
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
    *,
    currency_symbol: str = "$",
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
        est_savings = round(combined - sorted_items[0].yearly_cost, 2)
        default_rec = (
            f"You pay for {len(sorted_items)} {cat.replace('_', ' ')} services "
            f"({', '.join(i.merchant for i in sorted_items)}). Consolidating into a single "
            f"plan or annual tier could save ~{currency_symbol}{est_savings:,.2f}/year."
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


def build_offline_overlap_analysis(
    findings: list[SubscriptionFinding],
    *,
    currency_symbol: str = "$",
) -> dict[str, Any]:
    """Deterministic offline category classification and overlap calculation."""
    cats = {f.merchant: _offline_classify_merchant(f.merchant) for f in findings}
    return _finalize_overlap_result(findings, cats, {}, currency_symbol=currency_symbol)


def analyze_category_overlaps(
    findings: list[SubscriptionFinding],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    currency_code: str = "USD",
    currency_symbol: str = "$",
) -> tuple[dict[str, Any], bool, str | None]:
    """Classify subscriptions via Gemini structured JSON and compute bundle/overlap savings."""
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
            build_offline_overlap_analysis(findings, currency_symbol=currency_symbol),
            False,
            "No GEMINI_API_KEY configured—showing offline category overlap analysis.",
        )

    if genai is None:
        return (
            build_offline_overlap_analysis(findings, currency_symbol=currency_symbol),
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
            currency_symbol=currency_symbol,
        )
        return result, True, None
    except Exception as exc:
        return (
            build_offline_overlap_analysis(findings, currency_symbol=currency_symbol),
            False,
            f"Could not reach Gemini API ({exc})—showing offline category overlap analysis.",
        )


def build_copilot_tools(
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
) -> tuple[list[Any], list[str]]:
    """Build deterministic Python tool functions bound to the current findings.

    Returns:
        (tool_functions, call_log) where call_log records every tool name invoked.
    """
    call_log: list[str] = []

    def get_spend_summary() -> dict[str, Any]:
        """Return total subscription count, monthly cost, yearly cost, hike count, and trial count."""
        call_log.append("get_spend_summary")
        return dict(summary)

    def list_subscriptions(cycle: str = "", only_flagged: bool = False) -> list[dict[str, Any]]:
        """List detected subscriptions, optionally filtered by cycle ('weekly','monthly','quarterly','annual') or flagged anomalies."""
        call_log.append("list_subscriptions")
        cycle_norm = cycle.strip().lower()
        out = []
        for f in findings:
            if cycle_norm and f.cycle.lower() != cycle_norm:
                continue
            is_flagged = f.price_hike or f.usage_creep or f.forgotten_trial or f.duplicate_charges > 0
            if only_flagged and not is_flagged:
                continue
            out.append(
                {
                    "merchant": f.merchant,
                    "cycle": f.cycle,
                    "latest_amount": f.latest_amount,
                    "monthly_cost": f.monthly_cost,
                    "yearly_cost": f.yearly_cost,
                    "price_hike": f.price_hike,
                    "old_price": f.old_price,
                    "new_price": f.new_price,
                    "usage_creep": f.usage_creep,
                    "forgotten_trial": f.forgotten_trial,
                    "duplicate_charges": f.duplicate_charges,
                    "confidence_score": f.confidence_score,
                }
            )
        return out

    def simulate_cancellation(merchants: list[str], years: int = 1) -> dict[str, Any]:
        """Compute exact monthly, yearly, and multi-year savings if the given merchant names are cancelled."""
        call_log.append("simulate_cancellation")
        years_clamped = max(1, min(int(years), 30))
        targets = [m.strip().lower() for m in merchants if str(m).strip()]

        matched: list[SubscriptionFinding] = []
        unmatched: list[str] = []
        seen: set[str] = set()

        for target in targets:
            hit = next(
                (f for f in findings if target in f.merchant.lower() or f.merchant.lower() in target),
                None,
            )
            if hit is not None and hit.merchant not in seen:
                matched.append(hit)
                seen.add(hit.merchant)
            elif hit is None:
                unmatched.append(target)

        monthly_saved = round(sum(f.monthly_cost for f in matched), 2)
        yearly_saved = round(sum(f.yearly_cost for f in matched), 2)
        multi_year_saved = round(yearly_saved * years_clamped, 2)
        remaining_monthly = round(float(summary["monthly_cost"]) - monthly_saved, 2)
        remaining_yearly = round(float(summary["yearly_cost"]) - yearly_saved, 2)

        return {
            "cancelled_merchants": [f.merchant for f in matched],
            "unmatched_names": unmatched,
            "years": years_clamped,
            "monthly_savings": monthly_saved,
            "yearly_savings": yearly_saved,
            "multi_year_savings": multi_year_saved,
            "remaining_monthly_cost": max(0.0, remaining_monthly),
            "remaining_yearly_cost": max(0.0, remaining_yearly),
        }

    def get_overlaps_and_anomalies() -> dict[str, Any]:
        """Return all price hikes, usage-creep bills, forgotten trials, duplicate charges, and overlapping categories."""
        call_log.append("get_overlaps_and_anomalies")
        overlap_data = build_offline_overlap_analysis(findings)
        return {
            "price_hikes": [
                {
                    "merchant": f.merchant,
                    "old_price": f.old_price,
                    "new_price": f.new_price,
                    "usage_creep": f.usage_creep,
                    "yearly_cost": f.yearly_cost,
                }
                for f in findings
                if f.price_hike
            ],
            "forgotten_trials": [
                {"merchant": f.merchant, "latest_amount": f.latest_amount, "yearly_cost": f.yearly_cost}
                for f in findings
                if f.forgotten_trial
            ],
            "duplicate_charges": [
                {"merchant": f.merchant, "duplicate_charges": f.duplicate_charges, "latest_amount": f.latest_amount}
                for f in findings
                if f.duplicate_charges > 0
            ],
            "category_overlaps": overlap_data["overlaps"],
            "total_consolidation_savings": overlap_data["total_consolidation_savings"],
        }

    return [
        get_spend_summary,
        list_subscriptions,
        simulate_cancellation,
        get_overlaps_and_anomalies,
    ], call_log


def _offline_copilot_answer(
    question: str,
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
    *,
    currency_symbol: str = "$",
) -> tuple[str, list[str]]:
    """Deterministic fallback answer using the exact same Python tools."""
    tools, call_log = build_copilot_tools(findings, summary)
    get_spend_summary, list_subscriptions, simulate_cancellation, get_overlaps_and_anomalies = tools

    q = question.lower()
    years_match = re.search(r"(\d+)\s*(?:year|yr)", q)
    years = int(years_match.group(1)) if years_match else 1

    if "cancel" in q or "save" in q:
        flagged = list_subscriptions(only_flagged=True)
        # Check if user named specific merchants, otherwise simulate cancelling flagged ones
        named = [f.merchant for f in findings if f.merchant.lower() in q]
        targets = named or [item["merchant"] for item in flagged]
        if targets:
            sim = simulate_cancellation(targets, years=years)
            merchants_str = ", ".join(sim["cancelled_merchants"])
            return (
                f"Cancelling **{merchants_str}** saves **{currency_symbol}{sim['monthly_savings']:,.2f}/month** "
                f"(**{currency_symbol}{sim['yearly_savings']:,.2f}/year**), or **{currency_symbol}{sim['multi_year_savings']:,.2f}** "
                f"over {sim['years']} {'year' if sim['years'] == 1 else 'years'}. "
                f"Your remaining recurring spend would drop to **{currency_symbol}{sim['remaining_monthly_cost']:,.2f}/month**."
            ), call_log

    if "overlap" in q or "bundle" in q or "duplicate" in q:
        anom = get_overlaps_and_anomalies()
        overlaps = anom["category_overlaps"]
        if overlaps:
            lines = [
                f"- **{o['label']}:** {' + '.join(o['merchants'])} "
                f"({currency_symbol}{o['combined_yearly_cost']:,.2f}/yr combined; save ~{currency_symbol}{o['estimated_savings']:,.2f}/yr)"
                for o in overlaps
            ]
            return (
                "Overlapping categories detected:\n"
                + "\n".join(lines)
                + f"\n\nTotal estimated consolidation savings: **{currency_symbol}{anom['total_consolidation_savings']:,.2f}/year**."
            ), call_log
        return "No overlapping subscription categories were detected.", call_log

    # Default: top 3 most expensive + overall summary
    s = get_spend_summary()
    subs = list_subscriptions()
    top3 = ", ".join(f"**{item['merchant']}** ({currency_symbol}{item['yearly_cost']:,.2f}/yr)" for item in subs[:3])
    return (
        f"You have **{s['subscription_count']} subscriptions** totaling **{currency_symbol}{s['monthly_cost']:,.2f}/month** "
        f"(**{currency_symbol}{s['yearly_cost']:,.2f}/year**). Your top recurring expenses are {top3}."
    ), call_log


def ask_subscription_copilot(
    question: str,
    findings: list[SubscriptionFinding],
    summary: dict[str, float | int],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    currency_code: str = "USD",
    currency_symbol: str = "$",
) -> tuple[str, list[str], bool, str | None]:
    """Answer a user question about their subscriptions via Gemini function calling.

    All numbers are computed by deterministic Python tools so the model never
    guesses or hallucinates arithmetic.

    Returns:
        (answer_markdown, tools_called, used_llm, warning_message)
    """
    if not findings:
        return "Load a statement with recurring subscriptions first to ask questions.", [], False, None

    q = question.strip()
    if not q:
        return "Ask a question about your subscriptions, overlaps, or cancellation savings.", [], False, None

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        ans, calls = _offline_copilot_answer(q, findings, summary, currency_symbol=currency_symbol)
        return ans, calls, False, "No GEMINI_API_KEY configured—answered via offline deterministic tools."

    if genai is None or genai_types is None:
        ans, calls = _offline_copilot_answer(q, findings, summary, currency_symbol=currency_symbol)
        return ans, calls, False, "google-genai is not installed—answered via offline deterministic tools."

    tools, call_log = build_copilot_tools(findings, summary)
    system_instruction = (
        "You are a precise personal finance copilot for Subscription Leak Finder. "
        "ALWAYS call the provided Python tools to inspect subscriptions, anomalies, overlaps, "
        "or simulate cancellations before answering—never invent merchants, prices, or arithmetic. "
        f"Format all amounts using {currency_symbol} ({currency_code}). Keep answers concise (under 140 words) in clean Markdown with exact figures from the tools."
    )

    try:
        config = genai_types.GenerateContentConfig(
            tools=tools,
            system_instruction=system_instruction,
        )
        answer = _call_gemini(q, resolved_key, model=model, config=config)
        # Deduplicate while preserving call order
        unique_calls = list(dict.fromkeys(call_log))
        return answer, unique_calls, True, None
    except Exception as exc:
        ans, calls = _offline_copilot_answer(q, findings, summary, currency_symbol=currency_symbol)
        return (
            ans,
            list(dict.fromkeys(calls)),
            False,
            f"Could not reach Gemini API ({exc})—answered via offline deterministic tools.",
        )


def label_ambiguous_merchants(
    raw_names: Iterable[str],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, str]:
    """Optional helper to map cryptic bank descriptors to clean brand names."""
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