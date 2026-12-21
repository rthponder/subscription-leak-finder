"""Statistical recurrence, changepoint, usage-creep, and duplicate-charge engine (Pillar 3).

Pure NumPy/Pandas time-series analysis with zero heavy external dependencies:
- Duplicate-charge detection (same amount within <= 2 days)
- Continuous periodicity & confidence scoring (0.0 - 1.0)
- Single-split SSE changepoint detection for sharp price hikes
- OLS trend + R^2 detector for gradual usage-based SaaS/cloud creep
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

CYCLES: dict[str, int] = {
    "weekly": 7,
    "monthly": 30,
    "quarterly": 90,
    "annual": 365,
}


@dataclass(frozen=True)
class PeriodicityResult:
    """Outcome of statistical periodicity scoring for a merchant's charge dates."""

    cycle: str
    cycle_days: int
    is_regular: bool
    confidence_score: float
    confidence_label: str  # "high" | "medium" | "low"


@dataclass(frozen=True)
class AmountAnalysis:
    """Outcome of stability, changepoint (price hike), and usage-creep analysis."""

    is_valid_recurring: bool
    typical_amount: float
    price_hike: bool
    usage_creep: bool
    old_price: float | None
    new_price: float | None


def detect_duplicate_charges(
    df: pd.DataFrame,
    *,
    max_days: int = 2,
    amount_rel_tol: float = 0.01,
) -> tuple[pd.DataFrame, int]:
    """Identify and separate accidental duplicate charges within `max_days`.

    Returns:
        (deduplicated_df, duplicate_count)
    """
    if len(df) < 2:
        return df, 0

    ordered = df.sort_values("date").reset_index(drop=True)
    keep_indices = [0]
    duplicates = 0

    for i in range(1, len(ordered)):
        prev_idx = keep_indices[-1]
        gap_days = int((ordered["date"].iloc[i] - ordered["date"].iloc[prev_idx]).days)
        prev_amt = float(ordered["amount"].iloc[prev_idx])
        cur_amt = float(ordered["amount"].iloc[i])

        same_amount = prev_amt > 0 and abs(cur_amt - prev_amt) / prev_amt <= amount_rel_tol
        if 0 <= gap_days <= max_days and same_amount:
            duplicates += 1
        else:
            keep_indices.append(i)

    return ordered.iloc[keep_indices].reset_index(drop=True), duplicates


def score_periodicity(
    dates: pd.Series,
    *,
    min_charges: int = 3,
    gap_tolerance: float = 0.20,
) -> PeriodicityResult | None:
    """Match billing cycle and compute a calibrated continuous confidence score (0.0-1.0).

    Handles calendar jitter, single missed cycles (2x), and short pauses (3x)
    while rejecting irregular one-off spending.
    """
    n = len(dates)
    if n < 2:
        return None

    gaps = dates.sort_values().diff().dropna().dt.days.astype(int).to_numpy()
    if len(gaps) == 0:
        return None

    median_gap = float(np.median(gaps))

    best_name: str | None = None
    best_days = 0
    best_err = float("inf")
    for name, days in CYCLES.items():
        rel_err = abs(median_gap - days) / days
        if rel_err <= gap_tolerance and rel_err < best_err:
            best_name = name
            best_days = days
            best_err = rel_err

    if best_name is None:
        return None

    # Enforce minimum history (allow 2-charge annual subscriptions at lower confidence)
    if n < min_charges and not (best_name == "annual" and n == 2):
        return None

    on_cycle_mask = np.abs(gaps - best_days) <= (best_days * gap_tolerance)
    # Allow occasional missed cycle (2x) or short 2-month pause (3x)
    missed_mask = (
        (np.abs(gaps - 2 * best_days) <= (2 * best_days * gap_tolerance))
        | (np.abs(gaps - 3 * best_days) <= (3 * best_days * gap_tolerance))
    )

    on_cycle_ratio = float(np.mean(on_cycle_mask))
    explained_ratio = float(np.mean(on_cycle_mask | missed_mask))

    is_regular = (explained_ratio >= 0.80) and (on_cycle_ratio >= 0.70)
    if not is_regular:
        return None

    # Calibrated continuous confidence score combining:
    # 1. On-cycle alignment ratio
    # 2. Tightness of on-cycle gaps (exp(-CV))
    # 3. History depth (more charges -> higher certainty)
    on_cycle_gaps = gaps[on_cycle_mask]
    if len(on_cycle_gaps) > 1 and float(np.mean(on_cycle_gaps)) > 0:
        cv = float(np.std(on_cycle_gaps) / np.mean(on_cycle_gaps))
    else:
        cv = best_err
    tightness = math.exp(-3.0 * cv)
    depth = 1.0 - math.exp(-n / 3.5)

    score = 0.45 * on_cycle_ratio + 0.30 * tightness + 0.25 * depth
    if best_name == "annual" and n == 2:
        score = min(score, 0.55)
    score = round(float(np.clip(score, 0.0, 1.0)), 3)

    if best_name == "annual" and n == 2:
        label = "low"
    elif score >= 0.75:
        label = "high"
    elif score >= 0.55:
        label = "medium"
    else:
        label = "low"

    return PeriodicityResult(
        cycle=best_name,
        cycle_days=best_days,
        is_regular=True,
        confidence_score=score,
        confidence_label=label,
    )


def analyze_amount_series(
    core_amounts: list[float],
    *,
    amount_tolerance: float = 0.10,
    hike_threshold: float = 0.05,
    creep_r2_threshold: float = 0.85,
    creep_min_growth: float = 0.15,
) -> AmountAnalysis:
    """Analyze a charge amount series for stability, step price hikes, or usage creep.

    1. Single-split SSE changepoint search detects sharp step-up price hikes.
    2. OLS linear trend + R^2 detects sustained monotonic usage-based creep (e.g. cloud/API).
    3. Median-band stability validates fixed recurring charges and rejects erratic noise.
    """
    arr = np.asarray(core_amounts, dtype=np.float64)
    n = len(arr)
    typical = round(float(np.median(arr)), 2)
    latest = float(arr[-1])

    # 1. Single-split SSE changepoint search for sharp step-function price hike
    if n >= 3:
        best_split = -1
        best_sse = float("inf")
        for k in range(1, n):
            left = arr[:k]
            right = arr[k:]
            sse = float(np.sum((left - np.mean(left)) ** 2) + np.sum((right - np.mean(right)) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_split = k

        if best_split > 0:
            left_med = float(np.median(arr[:best_split]))
            right_med = float(np.median(arr[best_split:]))
            if left_med > 0 and (right_med - left_med) / left_med > hike_threshold:
                left_ok = np.mean(np.abs(arr[:best_split] - left_med) / left_med <= amount_tolerance)
                right_ok = np.mean(np.abs(arr[best_split:] - right_med) / right_med <= amount_tolerance)
                if left_ok >= 0.75 and right_ok >= 0.75:
                    return AmountAnalysis(
                        is_valid_recurring=True,
                        typical_amount=typical,
                        price_hike=True,
                        usage_creep=False,
                        old_price=round(left_med, 2),
                        new_price=round(right_med, 2),
                    )

    # 2. Fixed-amount stability check
    stable_ratio = float(np.mean(np.abs(arr - typical) / max(typical, 1e-9) <= amount_tolerance))
    if stable_ratio >= 0.75:
        # Check last-point hike (e.g. 2-charge edge case)
        price_hike = False
        old_price: float | None = None
        new_price: float | None = None
        if n >= 2:
            earlier_med = float(np.median(arr[:-1]))
            if earlier_med > 0 and (latest - earlier_med) / earlier_med > hike_threshold:
                price_hike = True
                old_price = round(earlier_med, 2)
                new_price = round(latest, 2)
        return AmountAnalysis(
            is_valid_recurring=True,
            typical_amount=typical,
            price_hike=price_hike,
            usage_creep=False,
            old_price=old_price,
            new_price=new_price,
        )

    # 3. Monotonic usage-based creep check (OLS slope + R^2)
    if n >= 4 and arr[0] > 0:
        x = np.arange(n, dtype=np.float64)
        slope, intercept = np.polyfit(x, arr, 1)
        preds = slope * x + intercept
        ss_res = float(np.sum((arr - preds) ** 2))
        ss_tot = float(np.sum((arr - np.mean(arr)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        total_growth = (latest - float(arr[0])) / float(arr[0])
        non_decreasing_steps = float(np.mean(np.diff(arr) >= -0.02 * arr[:-1]))

        if (
            slope > 0
            and r2 >= creep_r2_threshold
            and total_growth >= creep_min_growth
            and non_decreasing_steps >= 0.75
        ):
            return AmountAnalysis(
                is_valid_recurring=True,
                typical_amount=typical,
                price_hike=True,
                usage_creep=True,
                old_price=round(float(arr[0]), 2),
                new_price=round(latest, 2),
            )

    return AmountAnalysis(
        is_valid_recurring=False,
        typical_amount=typical,
        price_hike=False,
        usage_creep=False,
        old_price=None,
        new_price=None,
    )