"""Ground-truth evaluation benchmark for Subscription Leak Finder.

Generates realistic, adversarial 12-month bank statements with known ground-truth
subscription labels (including unseen processor-prefixed merchants, price hikes,
forgotten trials, gradual usage creep, paused/resumed billing, duplicate glitches,
and adversarial one-off noise) and evaluates detector precision, recall, F1,
and latency.

Usage:
    python benchmark.py                       # Run 20-statement benchmark on v1 detector
    python benchmark.py --runs 30 --out v1.json
    python benchmark.py --compare v1.json     # Side-by-side delta vs saved baseline
    python benchmark.py --min-f1 0.80         # CI regression gate (exits non-zero if below)
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from detector import SubscriptionFinding, detect_subscriptions


@dataclass(frozen=True)
class GroundTruthSub:
    """Ground-truth label for a single seeded subscription."""

    canonical_id: str
    match_tokens: tuple[str, ...]
    cycle: str
    category: str  # standard | unseen_prefix | creep | paused | duplicate_glitch
    price_hike: bool = False
    forgotten_trial: bool = False


@dataclass
class Scenario:
    """Single synthetic statement paired with its ground-truth subscriptions."""

    seed: int
    df: pd.DataFrame
    truth: list[GroundTruthSub]


def _add_months(d: date, months: int) -> date:
    year = d.year + (d.month - 1 + months) // 12
    month = (d.month - 1 + months) % 12 + 1
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return date(year, month, min(d.day, last_day))


def _jitter(d: date, rng: random.Random, max_days: int = 1) -> date:
    return d + timedelta(days=rng.randint(-max_days, max_days))


def _code(rng: random.Random) -> str:
    return str(rng.randint(1000, 9999))


def generate_benchmark_scenario(seed: int) -> Scenario:
    """Generate one challenging 12-month statement with exact ground truth."""
    rng = random.Random(seed)
    end = date(2026, 12, 20)
    start = end - timedelta(days=365)
    rows: list[tuple[date, str, float]] = []
    truth: list[GroundTruthSub] = []

    def _monthly_dates(day_of_month: int, months: list[int]) -> list[date]:
        base = date(start.year, start.month, min(day_of_month, 28))
        if base < start:
            base = _add_months(base, 1)
        out = []
        for m in months:
            dt = _jitter(_add_months(base, m), rng, 1)
            if start <= dt <= end:
                out.append(dt)
        return out

    # 1. Standard known brand + price hike (Netflix)
    netflix_names = [
        lambda: f"NFLX*DIGITAL {_code(rng)}",
        lambda: f"NETFLIX.COM {_code(rng)}",
        lambda: "Netflix Inc",
    ]
    for idx, dt in enumerate(_monthly_dates(4, list(range(12)))):
        rows.append((dt, rng.choice(netflix_names)(), 15.49 if idx < 7 else 17.99))
    truth.append(
        GroundTruthSub("netflix", ("netflix", "nflx"), "monthly", "standard", price_hike=True)
    )

    # 2. Standard weekly (NYT)
    nyt_names = [
        lambda: f"NYTIMES*DIGITAL {_code(rng)}",
        lambda: "NYTIMES DIGITAL",
        lambda: f"NYTimes.com {_code(rng)}",
    ]
    cur = start + timedelta(days=2)
    while cur <= end:
        rows.append((cur, rng.choice(nyt_names)(), 4.25))
        cur += timedelta(days=7)
    truth.append(GroundTruthSub("nyt", ("nyt", "nytimes"), "weekly", "standard"))

    # 3. Standard quarterly (Dropbox)
    dropbox_names = [
        lambda: f"DROPBOX*PLUS {_code(rng)}",
        lambda: "DROPBOX INC",
        lambda: f"Dropbox*QTRLY {_code(rng)}",
    ]
    q = start + timedelta(days=14)
    while q <= end:
        rows.append((_jitter(q, rng, 1), rng.choice(dropbox_names)(), 35.97))
        q += timedelta(days=91)
    truth.append(GroundTruthSub("dropbox", ("dropbox",), "quarterly", "standard"))

    # 4. Unseen merchant with payment-processor prefixes (Patreon)
    patreon_names = [
        lambda: f"PAYPAL *PATREON {_code(rng)}",
        lambda: f"PATREON* MEMBERSHIP {_code(rng)}",
        lambda: "PATREON INC SAN FRAN",
        lambda: f"SP * PATREON {_code(rng)}",
    ]
    for dt in _monthly_dates(8, list(range(10))):
        rows.append((dt, rng.choice(patreon_names)(), 8.00))
    truth.append(
        GroundTruthSub("patreon", ("patreon",), "monthly", "unseen_prefix")
    )

    # 5. Unseen merchant + price hike (Figma)
    figma_names = [
        lambda: f"FIGMA INC {_code(rng)}",
        lambda: "FIGMA*PRO PLAN",
        lambda: "Figma Professional",
        lambda: f"STRIPE*FIGMA {_code(rng)}",
    ]
    for idx, dt in enumerate(_monthly_dates(12, list(range(11)))):
        rows.append((dt, rng.choice(figma_names)(), 12.00 if idx < 6 else 15.00))
    truth.append(
        GroundTruthSub("figma", ("figma",), "monthly", "unseen_prefix", price_hike=True)
    )

    # 6. Unseen merchant + forgotten trial (Notion)
    notion_names = [
        lambda: f"NOTION LABS INC {_code(rng)}",
        lambda: "NOTION.SO",
        lambda: f"SQ *NOTION PLUS {_code(rng)}",
    ]
    for idx, dt in enumerate(_monthly_dates(16, list(range(6, 12)))):
        rows.append((dt, rng.choice(notion_names)(), 0.50 if idx == 0 else 10.00))
    truth.append(
        GroundTruthSub("notion", ("notion",), "monthly", "unseen_prefix", forgotten_trial=True)
    )

    # 7. Gradual usage-based creep (AWS / API spend creeping ~12% per month)
    aws_names = [
        lambda: f"AWS CLOUD SVCS {_code(rng)}",
        lambda: "AMAZON WEB SERVICES",
        lambda: f"AWS*USAGE {_code(rng)}",
    ]
    base_amt = 18.00
    for idx, dt in enumerate(_monthly_dates(20, list(range(10)))):
        amt = round(base_amt * (1.12 ** idx), 2)
        rows.append((dt, rng.choice(aws_names)(), amt))
    truth.append(
        GroundTruthSub("aws", ("aws", "amazon web"), "monthly", "creep", price_hike=True)
    )

    # 8. Paused-and-resumed subscription (Peloton: active 4m, paused 2m, active 4m)
    peloton_names = [
        lambda: f"PELOTON*MEMBERSHIP {_code(rng)}",
        lambda: "ONE PELOTON INTERACTIVE",
        lambda: f"PELOTON CYCLE {_code(rng)}",
    ]
    for dt in _monthly_dates(22, [0, 1, 2, 3, 6, 7, 8, 9]):
        rows.append((dt, rng.choice(peloton_names)(), 44.00))
    truth.append(
        GroundTruthSub("peloton", ("peloton",), "monthly", "paused")
    )

    # 9. Duplicate-billing glitch (Linear: normal monthly + accidental double charge 1 day later)
    linear_names = [
        lambda: f"LINEAR.APP {_code(rng)}",
        lambda: "LINEAR SOFTWARE INC",
        lambda: f"SQ *LINEAR APP {_code(rng)}",
    ]
    lin_dates = _monthly_dates(25, list(range(8)))
    for idx, dt in enumerate(lin_dates):
        rows.append((dt, rng.choice(linear_names)(), 10.00))
        if idx == 4:
            # Accidental duplicate billing 1 day later
            rows.append((dt + timedelta(days=1), rng.choice(linear_names)(), 10.00))
    truth.append(
        GroundTruthSub("linear", ("linear",), "monthly", "duplicate_glitch")
    )

    # 10. Adversarial one-off noise (frequent coffee/food at similar prices on irregular days)
    total_days = (end - start).days
    for _ in range(18):
        dt = start + timedelta(days=rng.randint(0, total_days))
        rows.append((dt, f"STARBUCKS STORE #{rng.randint(100, 999)}", round(rng.uniform(5.25, 6.75), 2)))
    for _ in range(12):
        dt = start + timedelta(days=rng.randint(0, total_days))
        rows.append((dt, f"CHIPOTLE ONLINE #{rng.randint(100, 999)}", round(rng.uniform(11.50, 14.50), 2)))

    # General one-off spending noise (~140 transactions)
    one_off_pool = [
        "TRADER JOES", "WHOLE FOODS MKT", "UBER *TRIP", "LYFT *RIDE",
        "TARGET", "CVS/PHARMACY", "SWEETGREEN", "SHELL OIL",
        "AMZN MKTP US", "WALGREENS", "LOCAL BAKERY", "BEST BUY",
        "HOME DEPOT", "AIRBNB", "BLUE BOTTLE COFFEE", "PANERA BREAD",
    ]
    for _ in range(140):
        dt = start + timedelta(days=rng.randint(0, total_days))
        merch = f"{rng.choice(one_off_pool)} #{rng.randint(100, 9999)}"
        rows.append((dt, merch, round(rng.uniform(4.00, 160.00), 2)))

    rows.sort(key=lambda r: r[0])
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in rows]),
            "description": [r[1] for r in rows],
            "amount": [r[2] for r in rows],
        }
    )
    return Scenario(seed=seed, df=df, truth=truth)


def _match_finding(finding: SubscriptionFinding, truth_item: GroundTruthSub) -> bool:
    name = finding.merchant.lower()
    return any(tok in name for tok in truth_item.match_tokens)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_detector(
    detector_fn: Callable[[pd.DataFrame], list[SubscriptionFinding]],
    runs: int = 20,
    base_seed: int = 100,
) -> dict[str, object]:
    """Run detector across `runs` benchmark scenarios and aggregate metrics."""
    sub_tp = sub_fp = sub_fn = 0
    hike_tp = hike_fp = hike_fn = 0
    trial_tp = trial_fp = trial_fn = 0

    cat_hits: dict[str, int] = {}
    cat_total: dict[str, int] = {}
    latencies_ms: list[float] = []
    missed_examples: dict[str, int] = {}
    fp_examples: dict[str, int] = {}

    for i in range(runs):
        scenario = generate_benchmark_scenario(seed=base_seed + i)

        t0 = time.perf_counter()
        findings = detector_fn(scenario.df)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        matched_finding_indices: set[int] = set()

        for gt in scenario.truth:
            cat_total[gt.category] = cat_total.get(gt.category, 0) + 1
            match_idx: int | None = None
            for f_idx, f in enumerate(findings):
                if f_idx not in matched_finding_indices and _match_finding(f, gt):
                    match_idx = f_idx
                    break

            if match_idx is not None:
                matched_finding_indices.add(match_idx)
                sub_tp += 1
                cat_hits[gt.category] = cat_hits.get(gt.category, 0) + 1
                f = findings[match_idx]

                # Price hike scoring
                if gt.price_hike and f.price_hike:
                    hike_tp += 1
                elif gt.price_hike and not f.price_hike:
                    hike_fn += 1
                elif not gt.price_hike and f.price_hike:
                    hike_fp += 1

                # Trial scoring
                if gt.forgotten_trial and f.forgotten_trial:
                    trial_tp += 1
                elif gt.forgotten_trial and not f.forgotten_trial:
                    trial_fn += 1
                elif not gt.forgotten_trial and f.forgotten_trial:
                    trial_fp += 1
            else:
                sub_fn += 1
                missed_examples[gt.canonical_id] = missed_examples.get(gt.canonical_id, 0) + 1
                if gt.price_hike:
                    hike_fn += 1
                if gt.forgotten_trial:
                    trial_fn += 1

        # Unmatched findings are false positives
        for f_idx, f in enumerate(findings):
            if f_idx not in matched_finding_indices:
                sub_fp += 1
                fp_examples[f.merchant] = fp_examples.get(f.merchant, 0) + 1
                if f.price_hike:
                    hike_fp += 1
                if f.forgotten_trial:
                    trial_fp += 1

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    category_recall = {
        cat: round(cat_hits.get(cat, 0) / total, 4)
        for cat, total in sorted(cat_total.items())
    }

    return {
        "runs": runs,
        "subscription": _prf(sub_tp, sub_fp, sub_fn),
        "price_hike": _prf(hike_tp, hike_fp, hike_fn),
        "forgotten_trial": _prf(trial_tp, trial_fp, trial_fn),
        "category_recall": category_recall,
        "latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 2),
            "p95": round(sorted_lat[p95_idx], 2),
        },
        "top_missed": sorted(missed_examples.items(), key=lambda x: -x[1])[:8],
        "top_false_positives": sorted(fp_examples.items(), key=lambda x: -x[1])[:8],
    }


def _print_report(results: dict[str, object], baseline: dict[str, object] | None = None) -> None:
    print(f"\n=== Subscription Leak Finder Benchmark ({results['runs']} statements) ===")
    for key, label in [
        ("subscription", "Subscription Detection"),
        ("price_hike", "Price Hike Detection  "),
        ("forgotten_trial", "Forgotten Trial Det.  "),
    ]:
        m = results[key]
        delta = ""
        if baseline is not None:
            diff = m["f1"] - baseline[key]["f1"]
            delta = f"  (ΔF1: {diff:+.4f})"
        print(
            f"  {label} | P={m['precision']:.3f}  R={m['recall']:.3f}  "
            f"F1={m['f1']:.3f}  (TP={m['tp']}, FP={m['fp']}, FN={m['fn']}){delta}"
        )

    print("\nRecall by stress-test category:")
    for cat, rec in results["category_recall"].items():
        delta = ""
        if baseline is not None and cat in baseline["category_recall"]:
            diff = rec - baseline["category_recall"][cat]
            delta = f"  (Δ: {diff:+.3f})"
        print(f"  - {cat:18s}: {rec:.3f}{delta}")

    lat = results["latency_ms"]
    print(f"\nLatency: mean={lat['mean']:.2f} ms | p95={lat['p95']:.2f} ms")

    if results["top_missed"]:
        print("Most missed merchants:", ", ".join(f"{k} ({v})" for k, v in results["top_missed"]))
    if results["top_false_positives"]:
        print(
            "Top false positives:  ",
            ", ".join(f"{k} ({v})" for k, v in results["top_false_positives"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark subscription detection accuracy and latency.")
    parser.add_argument("--runs", type=int, default=20, help="Number of synthetic statements (default: 20)")
    parser.add_argument("--out", type=str, default="", help="Optional path to save JSON results")
    parser.add_argument("--compare", type=str, default="", help="Optional baseline JSON to compare against")
    parser.add_argument("--min-f1", type=float, default=0.0, help="CI gate: fail if subscription F1 < min-f1")
    args = parser.parse_args()

    results = evaluate_detector(detect_subscriptions, runs=args.runs)
    baseline = json.loads(Path(args.compare).read_text()) if args.compare else None
    _print_report(results, baseline=baseline)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nSaved benchmark report to {args.out}")

    if args.min_f1 > 0 and results["subscription"]["f1"] < args.min_f1:
        print(
            f"\nCI GATE FAILED: subscription F1 {results['subscription']['f1']:.3f} < {args.min_f1:.3f}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()