"""Unit tests for merchant normalization, cycle detection, price hikes, trials, and savings."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from detector import (
    DEFAULT_IGNORE_KEYWORDS,
    detect_subscriptions,
    group_merchants,
    normalize_merchant,
    summarize_findings,
)
from loader import load_transactions
from sample_data import generate_sample_dataframe


def _make_df(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in rows]),
            "description": [r[1] for r in rows],
            "amount": [r[2] for r in rows],
        }
    )


def test_normalize_merchant_variants():
    assert normalize_merchant("NFLX*DIGITAL 8882") == "netflix"
    assert normalize_merchant("Netflix Inc") == "netflix"
    assert normalize_merchant("NETFLIX.COM 4410") == "netflix"
    assert normalize_merchant("SPOTIFY USA 877-778") == "spotify"
    assert normalize_merchant("Spotify P248192") == "spotify"
    assert normalize_merchant("ADOBE *CREATIVE CLD") == "adobe"
    assert normalize_merchant("Adobe Systems 9921") == "adobe"


def test_fuzzy_group_merchants():
    names = ["hulu stream", "hulu streem", "hulu stream", "trader joes"]
    grouped = group_merchants(names, similarity_threshold=85.0)
    assert grouped["hulu stream"] == grouped["hulu streem"]
    assert grouped["trader joes"] != grouped["hulu stream"]


def test_cycle_detection_weekly_monthly_quarterly_annual():
    start = date(2026, 1, 1)
    rows: list[tuple[str, str, float]] = []
    # Weekly (6 charges)
    for i in range(6):
        rows.append(((start + timedelta(days=7 * i)).isoformat(), "WEEKLY BOX", 12.00))
    # Monthly (5 charges)
    for i in range(5):
        rows.append(((start + timedelta(days=30 * i)).isoformat(), "STREAMING PRO", 15.00))
    # Quarterly (4 charges)
    for i in range(4):
        rows.append(((start + timedelta(days=90 * i)).isoformat(), "CLOUD BACKUP", 30.00))
    # Annual (2 charges -> low confidence)
    rows.append((date(2025, 1, 10).isoformat(), "YEARLY PASS", 120.00))
    rows.append((date(2026, 1, 10).isoformat(), "YEARLY PASS", 120.00))

    findings = detect_subscriptions(_make_df(rows))
    by_name = {f.merchant: f for f in findings}

    assert by_name["Weekly Box"].cycle == "weekly"
    assert by_name["Streaming Pro"].cycle == "monthly"
    assert by_name["Cloud Backup"].cycle == "quarterly"
    assert by_name["Yearly Pass"].cycle == "annual"
    assert by_name["Yearly Pass"].confidence == "low"


def test_price_hike_detection():
    rows = [
        ("2026-01-05", "Netflix Inc", 15.49),
        ("2026-02-05", "NFLX*DIGITAL 1122", 15.49),
        ("2026-03-05", "NETFLIX.COM 3344", 15.49),
        ("2026-04-05", "Netflix Inc", 15.49),
        ("2026-05-05", "NFLX*DIGITAL 5566", 17.99),
    ]
    findings = detect_subscriptions(_make_df(rows))
    assert len(findings) == 1
    f = findings[0]
    assert f.price_hike is True
    assert f.old_price == 15.49
    assert f.new_price == 17.99
    assert f.monthly_cost == 17.99
    assert f.yearly_cost == round(17.99 * 12, 2)


def test_forgotten_trial_detection():
    rows = [
        ("2026-08-09", "ADOBE *CREATIVE CLD", 1.00),
        ("2026-09-09", "ADOBE INC 1234", 22.99),
        ("2026-10-09", "Adobe Systems 5678", 22.99),
        ("2026-11-09", "ADOBE *CREATIVE CLD", 22.99),
        ("2026-12-09", "ADOBE INC 9012", 22.99),
    ]
    findings = detect_subscriptions(_make_df(rows))
    assert len(findings) == 1
    assert findings[0].forgotten_trial is True
    assert findings[0].latest_amount == 22.99


def test_missed_charge_edge_case():
    # Monthly subscription with one missed month (60-day gap between Feb and Apr)
    rows = [
        ("2026-01-10", "GYM CLUB", 40.00),
        ("2026-02-10", "GYM CLUB", 40.00),
        ("2026-04-10", "GYM CLUB", 40.00),
        ("2026-05-10", "GYM CLUB", 40.00),
        ("2026-06-10", "GYM CLUB", 40.00),
    ]
    findings = detect_subscriptions(_make_df(rows))
    assert len(findings) == 1
    assert findings[0].cycle == "monthly"


def test_same_merchant_two_plans():
    rows = [
        ("2026-01-05", "ACME CLOUD", 9.99),
        ("2026-01-15", "ACME CLOUD", 29.99),
        ("2026-02-05", "ACME CLOUD", 9.99),
        ("2026-02-15", "ACME CLOUD", 29.99),
        ("2026-03-05", "ACME CLOUD", 9.99),
        ("2026-03-15", "ACME CLOUD", 29.99),
        ("2026-04-05", "ACME CLOUD", 9.99),
        ("2026-04-15", "ACME CLOUD", 29.99),
    ]
    findings = detect_subscriptions(_make_df(rows))
    assert len(findings) == 2
    amounts = sorted(f.typical_amount for f in findings)
    assert amounts == [9.99, 29.99]


def test_ignore_list_excludes_rent():
    rows = [
        ("2026-01-01", "AVALON RENT PAYMENT", 1800.00),
        ("2026-02-01", "AVALON RENT PAYMENT", 1800.00),
        ("2026-03-01", "AVALON RENT PAYMENT", 1800.00),
        ("2026-04-01", "AVALON RENT PAYMENT", 1800.00),
    ]
    assert len(detect_subscriptions(_make_df(rows))) == 1
    assert detect_subscriptions(_make_df(rows), ignore_keywords=DEFAULT_IGNORE_KEYWORDS) == []


def test_sample_data_end_to_end_exit_check(tmp_path):
    csv_path = tmp_path / "sample.csv"
    generate_sample_dataframe(layout="signed", seed=42).to_csv(csv_path, index=False)
    clean_df = load_transactions(csv_path)

    findings = detect_subscriptions(clean_df)
    found_names = {f.merchant for f in findings}
    expected_names = {
        "Netflix",
        "Spotify",
        "Apple iCloud",
        "NYT",
        "Adobe",
        "Dropbox",
        "Amazon Prime",
    }
    assert found_names == expected_names

    by_name = {f.merchant: f for f in findings}
    assert by_name["Netflix"].price_hike is True
    assert by_name["Netflix"].old_price == 15.49
    assert by_name["Netflix"].new_price == 17.99
    assert by_name["Adobe"].forgotten_trial is True
    assert by_name["NYT"].cycle == "weekly"
    assert by_name["Dropbox"].cycle == "quarterly"
    assert by_name["Amazon Prime"].cycle == "annual"

    summary = summarize_findings(findings)
    assert summary["subscription_count"] == 7
    assert summary["price_hike_count"] == 1
    assert summary["trial_count"] == 1
    assert summary["yearly_cost"] > 0