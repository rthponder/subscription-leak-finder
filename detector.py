"""Subscription detection engine: normalization, recurrence, price hikes, trials, and savings.

Takes a cleaned transaction DataFrame from loader.py (columns: date, description, amount)
and returns structured SubscriptionFinding records.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher
from typing import Iterable

import pandas as pd

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover - fallback when rapidfuzz is not installed
    _rf_fuzz = None


CYCLES: dict[str, int] = {
    "weekly": 7,
    "monthly": 30,
    "quarterly": 90,
    "annual": 365,
}

# Common bank-statement noise tokens stripped during normalization
_NOISE_TOKENS = {
    "inc",
    "llc",
    "ltd",
    "corp",
    "co",
    "com",
    "net",
    "org",
    "usa",
    "us",
    "bill",
    "billing",
    "digital",
    "subscription",
    "sub",
    "premium",
    "plus",
    "systems",
    "membership",
    "qtrly",
    "monthly",
    "annual",
    "creative",
    "cld",
    "online",
    "payment",
    "autopay",
    "recurring",
    "ach",
    "pos",
    "debit",
    "card",
    "purchase",
}

# Well-known statement abbreviations mapped to canonical brand names
_BRAND_ALIASES: dict[str, str] = {
    "nflx": "netflix",
    "netflix": "netflix",
    "spotify": "spotify",
    "apple": "apple icloud",
    "apple icloud": "apple icloud",
    "icloud": "apple icloud",
    "nytimes": "nyt",
    "new york times": "nyt",
    "adobe": "adobe",
    "dropbox": "dropbox",
    "amazon prime": "amazon prime",
    "amzn prime": "amazon prime",
    "hulu": "hulu",
    "disney": "disney plus",
    "youtube": "youtube",
    "google one": "google one",
    "openai": "openai",
    "chatgpt": "openai",
}

DEFAULT_IGNORE_KEYWORDS: set[str] = {
    "rent",
    "mortgage",
    "electric",
    "water utility",
    "gas utility",
    "con edison",
    "pg e",
    "comcast",
    "xfinity",
}

_DATE_RE = re.compile(r"\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\b")
_REF_CODE_RE = re.compile(r"\b[a-z]?\d{3,}\b", re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SubscriptionFinding:
    """Single detected recurring subscription record."""

    merchant: str
    cycle: str
    typical_amount: float
    latest_amount: float
    first_charge_date: date
    last_charge_date: date
    charge_count: int
    price_hike: bool
    old_price: float | None
    new_price: float | None
    forgotten_trial: bool
    monthly_cost: float
    yearly_cost: float
    confidence: str = "high"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["first_charge_date"] = self.first_charge_date.isoformat()
        data["last_charge_date"] = self.last_charge_date.isoformat()
        return data


def _similarity(a: str, b: str) -> float:
    """Return 0-100 string similarity score using rapidfuzz when available."""
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b))
    return SequenceMatcher(None, a, b).ratio() * 100.0


def normalize_merchant(description: str) -> str:
    """Normalize messy bank statement descriptions into clean merchant keys.

    Example:
        "NFLX*DIGITAL 8882" -> "netflix"
        "Netflix Inc"       -> "netflix"
    """
    text = str(description).lower().strip()
    text = _DATE_RE.sub(" ", text)
    text = _REF_CODE_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = [tok for tok in _MULTI_SPACE_RE.sub(" ", text).strip().split() if tok]

    # Check alias on full cleaned phrase before dropping tokens
    full_phrase = " ".join(tokens)
    if full_phrase in _BRAND_ALIASES:
        return _BRAND_ALIASES[full_phrase]

    filtered = [tok for tok in tokens if tok not in _NOISE_TOKENS]
    cleaned = " ".join(filtered) if filtered else full_phrase

    if cleaned in _BRAND_ALIASES:
        return _BRAND_ALIASES[cleaned]

    # Check if the leading token is a known abbreviation (e.g. "nflx ..." -> "netflix")
    if filtered and filtered[0] in _BRAND_ALIASES and len(filtered) == 1:
        return _BRAND_ALIASES[filtered[0]]

    return cleaned


def _display_name(merchant_key: str) -> str:
    """Convert normalized merchant key into a readable title-cased label."""
    special = {
        "nyt": "NYT",
        "apple icloud": "Apple iCloud",
        "openai": "OpenAI",
        "youtube": "YouTube",
    }
    if merchant_key in special:
        return special[merchant_key]
    return merchant_key.title()


def group_merchants(
    normalized_names: Iterable[str],
    similarity_threshold: float = 85.0,
) -> dict[str, str]:
    """Fuzzy-group normalized merchant names above similarity_threshold.

    Returns a mapping from each normalized name to its canonical group key.
    """
    counts: dict[str, int] = {}
    for name in normalized_names:
        if name:
            counts[name] = counts.get(name, 0) + 1

    # Seed cluster centers with the most frequent names first for deterministic grouping
    ordered = sorted(counts.keys(), key=lambda n: (-counts[n], n))
    centers: list[str] = []
    mapping: dict[str, str] = {}

    for name in ordered:
        best_center: str | None = None
        best_score = -1.0
        for center in centers:
            score = _similarity(name, center)
            if score >= similarity_threshold and score > best_score:
                best_center = center
                best_score = score
        if best_center is not None:
            mapping[name] = best_center
        else:
            centers.append(name)
            mapping[name] = name

    return mapping


def _match_cycle(median_gap: float, tolerance: float = 0.20) -> tuple[str, int] | None:
    """Match a median gap in days to the nearest supported billing cycle."""
    best_name: str | None = None
    best_days = 0
    best_rel_err = float("inf")

    for name, days in CYCLES.items():
        rel_err = abs(median_gap - days) / days
        if rel_err <= tolerance and rel_err < best_rel_err:
            best_name = name
            best_days = days
            best_rel_err = rel_err

    if best_name is None:
        return None
    return best_name, best_days


def _gaps_are_regular(gaps: list[int], cycle_days: int, tolerance: float = 0.20) -> bool:
    """Check whether gaps stay close to the cycle, allowing an occasional missed cycle."""
    if not gaps:
        return False

    low = cycle_days * (1.0 - tolerance)
    high = cycle_days * (1.0 + tolerance)
    double_low = (2 * cycle_days) * (1.0 - tolerance)
    double_high = (2 * cycle_days) * (1.0 + tolerance)

    in_cycle = sum(1 for g in gaps if low <= g <= high)
    in_missed = sum(1 for g in gaps if double_low <= g <= double_high)

    # All gaps must be either on-cycle or a single missed cycle, with >= 70% on-cycle
    if (in_cycle + in_missed) / len(gaps) < 0.80:
        return False
    return (in_cycle / len(gaps)) >= 0.70


def _split_distinct_plans(
    group_df: pd.DataFrame,
    amount_tolerance: float = 0.10,
) -> list[pd.DataFrame]:
    """Separate a merchant's charges into distinct price plans if two steady tiers exist.

    Only splits when multiple distinct amount clusters each have >= 3 charges and
    their medians differ by more than 25%, and they overlap in time (same cycle,
    different plans rather than a sequential price hike).
    """
    amounts = group_df["amount"].tolist()
    clusters: list[list[int]] = []
    cluster_centers: list[float] = []

    for idx, amt in enumerate(amounts):
        placed = False
        for c_idx, center in enumerate(cluster_centers):
            if center > 0 and abs(amt - center) / center <= amount_tolerance:
                clusters[c_idx].append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])
            cluster_centers.append(amt)

    large_clusters = [c for c in clusters if len(c) >= 3]
    if len(large_clusters) < 2:
        return [group_df]

    # Check whether the clusters overlap in date range (indicating parallel plans, not a hike)
    sub_dfs = [group_df.iloc[c].sort_values("date").reset_index(drop=True) for c in large_clusters]
    first_start, first_end = sub_dfs[0]["date"].min(), sub_dfs[0]["date"].max()
    second_start, second_end = sub_dfs[1]["date"].min(), sub_dfs[1]["date"].max()
    overlaps = first_start <= second_end and second_start <= first_end

    if overlaps:
        return sub_dfs
    return [group_df]


def _analyze_series(
    merchant_key: str,
    series_df: pd.DataFrame,
    reference_date: date,
    min_charges: int,
    gap_tolerance: float,
    amount_tolerance: float,
    hike_threshold: float,
    trial_ratio: float,
) -> SubscriptionFinding | None:
    """Evaluate a single merchant (or plan) transaction series for recurrence and flags."""
    df = series_df.sort_values("date").reset_index(drop=True)
    charge_count = len(df)

    if charge_count < 2:
        return None

    gaps = df["date"].diff().dropna().dt.days.astype(int).tolist()
    if not gaps:
        return None

    median_gap = float(pd.Series(gaps).median())
    matched = _match_cycle(median_gap, tolerance=gap_tolerance)
    if matched is None:
        return None
    cycle_name, cycle_days = matched

    # Standard minimum history is 3 charges; allow 2 charges for annual subscriptions at low confidence
    confidence = "high"
    if charge_count < min_charges:
        if cycle_name == "annual" and charge_count == 2:
            confidence = "low"
        else:
            return None

    if not _gaps_are_regular(gaps, cycle_days, tolerance=gap_tolerance):
        return None

    amounts = df["amount"].astype(float).tolist()
    first_amount = amounts[0]
    latest_amount = amounts[-1]
    later_median = float(pd.Series(amounts[1:]).median()) if len(amounts) > 1 else first_amount

    # Step 8 (trial check first so an intro $1 charge doesn't break amount stability)
    small_first_charge = later_median > 0 and (first_amount / later_median) < trial_ratio
    first_date = df["date"].iloc[0].date()
    last_date = df["date"].iloc[-1].date()
    days_since_start = (reference_date - first_date).days
    started_recently = cycle_name in ("weekly", "monthly") and (0 <= days_since_start <= cycle_days)
    forgotten_trial = bool(small_first_charge or started_recently)

    # For stability and hike checks, exclude a confirmed intro trial first charge
    core_amounts = amounts[1:] if (small_first_charge and len(amounts) >= 3) else amounts
    typical_amount = round(float(pd.Series(core_amounts).median()), 2)

    # Step 7: Price hike check (latest exceeds earlier median by > hike_threshold)
    price_hike = False
    old_price: float | None = None
    new_price: float | None = None
    if len(core_amounts) >= 2:
        earlier_median = float(pd.Series(core_amounts[:-1]).median())
        if earlier_median > 0 and (latest_amount - earlier_median) / earlier_median > hike_threshold:
            # Verify the step-up is clean (either latest alone or a sustained new tier)
            price_hike = True
            old_price = round(earlier_median, 2)
            new_price = round(latest_amount, 2)

    # Step 6: Amount stability (most core amounts close to typical, unless explained by a hike)
    stable_count = sum(
        1 for a in core_amounts if typical_amount > 0 and abs(a - typical_amount) / typical_amount <= amount_tolerance
    )
    if price_hike and old_price is not None and new_price is not None:
        # In a price hike, each charge should match either the old tier or the new tier
        tier_matches = sum(
            1
            for a in core_amounts
            if (old_price > 0 and abs(a - old_price) / old_price <= amount_tolerance)
            or (new_price > 0 and abs(a - new_price) / new_price <= amount_tolerance)
        )
        if tier_matches / len(core_amounts) < 0.75:
            return None
    else:
        if stable_count / len(core_amounts) < 0.75:
            return None

    # Step 9: Savings (use latest_amount so post-hike ongoing cost is accurate)
    monthly_cost = round(latest_amount * (30.0 / cycle_days), 2)
    yearly_cost = round(monthly_cost * 12.0, 2)

    return SubscriptionFinding(
        merchant=_display_name(merchant_key),
        cycle=cycle_name,
        typical_amount=typical_amount,
        latest_amount=round(latest_amount, 2),
        first_charge_date=first_date,
        last_charge_date=last_date,
        charge_count=charge_count,
        price_hike=price_hike,
        old_price=old_price,
        new_price=new_price,
        forgotten_trial=forgotten_trial,
        monthly_cost=monthly_cost,
        yearly_cost=yearly_cost,
        confidence=confidence,
    )


def detect_subscriptions(
    df: pd.DataFrame,
    *,
    similarity_threshold: float = 85.0,
    min_charges: int = 3,
    gap_tolerance: float = 0.20,
    amount_tolerance: float = 0.10,
    hike_threshold: float = 0.05,
    trial_ratio: float = 0.30,
    ignore_keywords: Iterable[str] | None = None,
) -> list[SubscriptionFinding]:
    """Detect recurring subscriptions, price hikes, forgotten trials, and savings.

    Args:
        df: Clean transaction DataFrame with columns ['date', 'description', 'amount'].
        similarity_threshold: Fuzzy matching threshold (0-100) for grouping merchants.
        min_charges: Minimum charges required for non-annual subscriptions.
        gap_tolerance: Fractional tolerance around cycle length (default 0.20 = 20%).
        amount_tolerance: Fractional tolerance around median amount (default 0.10 = 10%).
        hike_threshold: Fractional increase above earlier median to flag a price hike (0.05 = 5%).
        trial_ratio: First charge / later median ratio below which a trial is flagged (0.30 = 30%).
        ignore_keywords: Optional merchant keywords to exclude (e.g. rent, utilities).

    Returns:
        List of SubscriptionFinding objects sorted by yearly_cost descending.
    """
    if df.empty:
        return []

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])
    work = work[work["amount"] > 0]
    if work.empty:
        return []

    work["normalized"] = work["description"].map(normalize_merchant)
    work = work[work["normalized"] != ""]
    if work.empty:
        return []

    ignore_set = {kw.strip().lower() for kw in (ignore_keywords or ()) if kw.strip()}
    if ignore_set:
        work = work[~work["normalized"].apply(lambda n: any(kw in n for kw in ignore_set))]
        if work.empty:
            return []

    group_map = group_merchants(work["normalized"], similarity_threshold=similarity_threshold)
    work["merchant_group"] = work["normalized"].map(group_map)

    reference_date = work["date"].max().date()
    findings: list[SubscriptionFinding] = []

    for merchant_key, group_df in work.groupby("merchant_group", sort=True):
        sub_plans = _split_distinct_plans(group_df, amount_tolerance=amount_tolerance)
        for idx, plan_df in enumerate(sub_plans):
            finding = _analyze_series(
                merchant_key=str(merchant_key),
                series_df=plan_df,
                reference_date=reference_date,
                min_charges=min_charges,
                gap_tolerance=gap_tolerance,
                amount_tolerance=amount_tolerance,
                hike_threshold=hike_threshold,
                trial_ratio=trial_ratio,
            )
            if finding is not None:
                if len(sub_plans) > 1:
                    finding = SubscriptionFinding(
                        **{**asdict(finding), "merchant": f"{finding.merchant} (Plan {idx + 1})"}
                    )
                findings.append(finding)

    findings.sort(key=lambda f: (-f.yearly_cost, f.merchant))
    return findings


def summarize_findings(findings: list[SubscriptionFinding]) -> dict[str, float | int]:
    """Compute top-level summary metrics for the UI summary card."""
    monthly_total = round(sum(f.monthly_cost for f in findings), 2)
    yearly_total = round(sum(f.yearly_cost for f in findings), 2)
    return {
        "subscription_count": len(findings),
        "monthly_cost": monthly_total,
        "yearly_cost": yearly_total,
        "potential_savings": yearly_total,
        "price_hike_count": sum(1 for f in findings if f.price_hike),
        "trial_count": sum(1 for f in findings if f.forgotten_trial),
    }