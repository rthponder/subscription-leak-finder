"""Generate 12 months of realistic synthetic bank statement data.

Seeds 7 subscriptions (weekly, monthly, quarterly, annual) including:
- 1 price hike (Netflix: $15.49 -> $17.99)
- 1 trial conversion (Adobe Creative Cloud: $1.00 -> $22.99)
- Messy merchant description variants for normalization testing
- Noisy one-off purchases and credits/refunds
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd

try:
    from faker import Faker
except ImportError:  # pragma: no cover - fallback when Faker is not installed
    Faker = None  # type: ignore[assignment]

LayoutType = Literal["signed", "debit_credit"]

_FALLBACK_MERCHANTS = [
    "TRADER JOES",
    "WHOLE FOODS MKT",
    "STARBUCKS STORE",
    "BLUE BOTTLE COFFEE",
    "UBER *TRIP",
    "LYFT *RIDE",
    "TARGET",
    "CVS/PHARMACY",
    "CHIPOTLE ONLINE",
    "SWEETGREEN",
    "SHELL OIL",
    "CHEVRON",
    "AMZN MKTP US",
    "WALGREENS",
    "LOCAL BAKERY",
    "PEETS COFFEE",
    "PANERA BREAD",
    "BEST BUY",
    "HOME DEPOT",
    "AIRBNB",
]


def _add_months(d: date, months: int) -> date:
    """Add calendar months while clamping the day to the target month's length."""
    year = d.year + (d.month - 1 + months) // 12
    month = (d.month - 1 + months) % 12 + 1
    # Days in month
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    last_day = (next_month - timedelta(days=1)).day
    return date(year, month, min(d.day, last_day))


def _jitter_date(d: date, rng: random.Random, max_days: int = 1) -> date:
    """Shift a billing date slightly to mimic weekend/bank posting delays."""
    return d + timedelta(days=rng.randint(-max_days, max_days))


def _rand_code(rng: random.Random) -> str:
    return f"{rng.randint(1000, 9999)}"


def generate_sample_dataframe(
    layout: LayoutType = "signed",
    seed: int = 42,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Build a 12-month synthetic bank statement DataFrame.

    Args:
        layout: Either "signed" (Date, Description, Amount; debits negative)
            or "debit_credit" (Date, Description, Debit, Credit).
        seed: Random seed for reproducible demo statements.
        end_date: Reference end date for the 12-month window (defaults to 2026-12-20).

    Returns:
        DataFrame sorted by Date ascending in the requested bank CSV layout.
    """
    if layout not in ("signed", "debit_credit"):
        raise ValueError(f"Unsupported layout '{layout}'. Expected 'signed' or 'debit_credit'.")

    rng = random.Random(seed)
    fake = Faker() if Faker is not None else None
    if fake is not None:
        fake.seed_instance(seed)

    end = end_date or date(2026, 12, 20)
    start = end - timedelta(days=365)

    # Raw records as (txn_date, description, signed_amount) where negative = debit, positive = credit
    rows: list[tuple[date, str, float]] = []

    # 1. Netflix (monthly) - PRICE HIKE from $15.49 -> $17.99 after 7 months (+16.1%)
    netflix_variants = [
        lambda: f"NFLX*DIGITAL {_rand_code(rng)}",
        lambda: f"NETFLIX.COM {_rand_code(rng)}",
        lambda: "Netflix Inc",
        lambda: f"NFLX*SUBSCRIPTION {_rand_code(rng)}",
    ]
    base = date(start.year, start.month, 5)
    if base < start:
        base = _add_months(base, 1)
    for idx in range(12):
        charge_date = _jitter_date(_add_months(base, idx), rng, max_days=1)
        if start <= charge_date <= end:
            amt = 15.49 if idx < 7 else 17.99
            rows.append((charge_date, rng.choice(netflix_variants)(), -amt))

    # 2. Spotify (monthly) - steady $11.99
    spotify_variants = [
        lambda: f"SPOTIFY USA {_rand_code(rng)}",
        lambda: f"Spotify P{rng.randint(100000, 999999)}",
        lambda: "SPOTIFY*PREMIUM",
    ]
    base = date(start.year, start.month, 11)
    if base < start:
        base = _add_months(base, 1)
    for idx in range(12):
        charge_date = _jitter_date(_add_months(base, idx), rng, max_days=1)
        if start <= charge_date <= end:
            rows.append((charge_date, rng.choice(spotify_variants)(), -11.99))

    # 3. iCloud+ (monthly) - steady $2.99
    icloud_variants = [
        lambda: f"APPLE.COM/BILL {_rand_code(rng)}",
        lambda: "APPLE.COM/BILL ICLOUD",
        lambda: f"Apple.com/Bill {rng.randint(1000, 9999)}",
    ]
    base = date(start.year, start.month, 18)
    if base < start:
        base = _add_months(base, 1)
    for idx in range(12):
        charge_date = _jitter_date(_add_months(base, idx), rng, max_days=1)
        if start <= charge_date <= end:
            rows.append((charge_date, rng.choice(icloud_variants)(), -2.99))

    # 4. NYT Digital (weekly) - steady $4.25
    nyt_variants = [
        lambda: f"NYTIMES*DIGITAL {_rand_code(rng)}",
        lambda: "NYTIMES DIGITAL",
        lambda: f"NYTimes.com {_rand_code(rng)}",
    ]
    cur = start + timedelta(days=3)
    while cur <= end:
        rows.append((cur, rng.choice(nyt_variants)(), -4.25))
        cur += timedelta(days=7)

    # 5. Adobe Creative Cloud (monthly) - FORGOTTEN TRIAL ($1.00 intro -> $22.99/mo)
    adobe_variants = [
        lambda: "ADOBE *CREATIVE CLD",
        lambda: f"ADOBE INC {_rand_code(rng)}",
        lambda: f"Adobe Systems {_rand_code(rng)}",
    ]
    trial_start = _add_months(end, -4).replace(day=9)
    for idx in range(5):
        charge_date = _jitter_date(_add_months(trial_start, idx), rng, max_days=1)
        if start <= charge_date <= end:
            amt = 1.00 if idx == 0 else 22.99
            rows.append((charge_date, rng.choice(adobe_variants)(), -amt))

    # 6. Dropbox Plus (quarterly) - steady $35.97 every ~90 days
    dropbox_variants = [
        lambda: f"DROPBOX*PLUS {_rand_code(rng)}",
        lambda: "DROPBOX INC",
        lambda: f"Dropbox*QTRLY {_rand_code(rng)}",
    ]
    q_date = start + timedelta(days=15)
    while q_date <= end:
        rows.append((_jitter_date(q_date, rng, max_days=1), rng.choice(dropbox_variants)(), -35.97))
        q_date += timedelta(days=91)

    # 7. Amazon Prime (annual) - $139.00, seen twice 365 days apart
    prime_variants = [
        lambda: f"AMAZON PRIME*{_rand_code(rng)}",
        lambda: "Amazon Prime Membership",
    ]
    rows.append((start + timedelta(days=1), prime_variants[0](), -139.00))
    rows.append((end, prime_variants[1](), -139.00))

    # 8. Noisy one-off purchases (~150 non-recurring expenses)
    total_days = (end - start).days
    for _ in range(150):
        txn_date = start + timedelta(days=rng.randint(0, total_days))
        if fake is not None and rng.random() < 0.45:
            merchant = f"{fake.company().upper()[:22]} #{rng.randint(10, 999)}"
        else:
            merchant = f"{rng.choice(_FALLBACK_MERCHANTS)} #{rng.randint(100, 9999)}"
        amount = round(rng.uniform(3.50, 145.00), 2)
        rows.append((txn_date, merchant, -amount))

    # 9. Credits and refunds (positive inflows that loader.py should drop)
    credit_templates = [
        ("DIRECT DEPOSIT PAYROLL", 2850.00),
        ("AMZN MKTP US REFUND", 34.99),
        ("VENMO CASHOUT", 85.00),
        ("TARGET RETURN CREDIT", 22.40),
    ]
    for m_idx in range(12):
        payday = _add_months(start, m_idx).replace(day=1)
        if start <= payday <= end:
            rows.append((payday, credit_templates[0][0], credit_templates[0][1]))
    for desc, amt in credit_templates[1:]:
        c_date = start + timedelta(days=rng.randint(10, total_days - 10))
        rows.append((c_date, desc, amt))

    rows.sort(key=lambda r: r[0])

    if layout == "signed":
        return pd.DataFrame(
            {
                "Date": [r[0].isoformat() for r in rows],
                "Description": [r[1] for r in rows],
                "Amount": [round(r[2], 2) for r in rows],
            }
        )

    # Separate Debit and Credit columns (both stored as positive numbers when present)
    debits = [round(-r[2], 2) if r[2] < 0 else None for r in rows]
    credits = [round(r[2], 2) if r[2] > 0 else None for r in rows]
    return pd.DataFrame(
        {
            "Date": [r[0].isoformat() for r in rows],
            "Description": [r[1] for r in rows],
            "Debit": debits,
            "Credit": credits,
        }
    )


def write_sample_csv(
    output_path: str | Path = "sample_statement.csv",
    layout: LayoutType = "signed",
    seed: int = 42,
) -> Path:
    """Generate and save a synthetic bank statement CSV to disk."""
    df = generate_sample_dataframe(layout=layout, seed=seed)
    path = Path(output_path)
    df.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a 12-month synthetic bank statement CSV."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="sample_statement.csv",
        help="Destination CSV path (default: sample_statement.csv)",
    )
    parser.add_argument(
        "--layout",
        choices=("signed", "debit_credit"),
        default="signed",
        help="CSV column layout to generate (default: signed)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()
    out = write_sample_csv(output_path=args.output, layout=args.layout, seed=args.seed)
    print(f"Wrote synthetic statement ({args.layout} layout) to {out}")


if __name__ == "__main__":
    main()