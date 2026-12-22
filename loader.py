"""CSV loader and cleaner for bank statements.

Supports two bank CSV layouts:
1. Single signed amount column: Date, Description, Amount (negative = debit, positive = credit)
2. Separate debit and credit columns: Date, Description, Debit, Credit

Also auto-detects the statement currency (USD, INR, EUR, GBP, CAD, AUD, JPY, SGD)
from an explicit Currency column, column headers, or currency symbols in amount cells.

Returns a clean DataFrame with standardized columns:
    date (datetime64[ns]), description (str), amount (float, positive debits only)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import IO, Any

import pandas as pd

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "EUR": "€",
    "GBP": "£",
    "CAD": "C$",
    "AUD": "A$",
    "JPY": "¥",
    "SGD": "S$",
}

_DATE_ALIASES = {
    "date",
    "transaction date",
    "txn date",
    "posted date",
    "posting date",
    "trans date",
}
_DESC_ALIASES = {
    "description",
    "merchant",
    "merchant name",
    "memo",
    "narration",
    "details",
    "payee",
    "name",
}
_AMOUNT_ALIASES = {
    "amount",
    "transaction amount",
    "txn amount",
    "amt",
}
_DEBIT_ALIASES = {
    "debit",
    "withdrawal",
    "withdrawals",
    "charge",
    "charges",
    "outflow",
    "debit amount",
}
_CREDIT_ALIASES = {
    "credit",
    "deposit",
    "deposits",
    "inflow",
    "credit amount",
}
_CURRENCY_COL_ALIASES = {
    "currency",
    "curr",
    "ccy",
    "currency code",
}

_CURRENCY_RE = re.compile(r"[^\d.\-+()]")
_HEADER_PARENS_RE = re.compile(r"\s*\([^)]*\)\s*")


class StatementLoadError(ValueError):
    """Raised when an uploaded CSV is empty or does not match a supported layout."""


def _find_column(columns: list[str], aliases: set[str]) -> str | None:
    normalized = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    # Also match headers with currency units in parentheses, e.g. "Amount (INR)" or "Debit (₹)"
    for col in columns:
        stripped = _HEADER_PARENS_RE.sub(" ", col).strip().lower()
        if stripped in aliases:
            return col
    return None


def detect_currency(raw: pd.DataFrame) -> str:
    """Auto-detect ISO currency code from Currency column, headers, or amount symbols.

    Falls back to 'USD' when the CSV contains plain unprefixed numbers.
    """
    cols = list(raw.columns)

    # 1. Explicit Currency column
    curr_col = _find_column(cols, _CURRENCY_COL_ALIASES)
    if curr_col is not None:
        vals = raw[curr_col].dropna().astype(str).str.strip().str.upper()
        for code in vals.value_counts().index:
            if code in CURRENCY_SYMBOLS:
                return code

    # 2. Check headers + sample amount/debit cell text for symbols or ISO codes
    probe_chunks = [str(c) for c in cols]
    for col in cols:
        if not pd.api.types.is_numeric_dtype(raw[col]):
            sample_vals = raw[col].dropna().astype(str).head(40).tolist()
            probe_chunks.extend(sample_vals)
    blob = " ".join(probe_chunks)

    # Symbol checks (ordered so multi-char symbols like C$/A$/S$ match before $)
    symbol_patterns: list[tuple[str, str]] = [
        (r"₹|\bINR\b|\bRs\.?\s*\d", "INR"),
        (r"€|\bEUR\b", "EUR"),
        (r"£|\bGBP\b", "GBP"),
        (r"¥|\bJPY\b", "JPY"),
        (r"C\$|\bCAD\b", "CAD"),
        (r"A\$|\bAUD\b", "AUD"),
        (r"S\$|\bSGD\b", "SGD"),
        (r"\$|\bUSD\b", "USD"),
    ]
    for pattern, code in symbol_patterns:
        if re.search(pattern, blob, re.IGNORECASE):
            return code

    return "USD"


def _parse_money(series: pd.Series) -> pd.Series:
    """Parse messy currency strings (e.g. '₹1,234.50', '($15.49)') into floats."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    def _clean_val(val: Any) -> float | None:
        if pd.isna(val):
            return None
        s = str(val).strip()
        if not s or s in {"-", "--", "N/A", "n/a"}:
            return None
        # Remove leading 'Rs.' before stripping non-numeric characters so the dot isn't kept
        s = re.sub(r"\bRs\.?\s*", "", s, flags=re.IGNORECASE)
        s = _CURRENCY_RE.sub("", s)
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        try:
            return float(s)
        except ValueError:
            return None

    return series.map(_clean_val).astype("float64")


def load_transactions_with_meta(source: str | Path | IO[Any]) -> tuple[pd.DataFrame, str]:
    """Load, validate, and clean a bank statement CSV, also returning detected currency code.

    Returns:
        (clean_df, currency_code) e.g. (df, "INR")
    """
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise StatementLoadError("The uploaded CSV file is empty.") from exc
    except Exception as exc:
        raise StatementLoadError(f"Could not read CSV file: {exc}") from exc

    if raw.empty:
        raise StatementLoadError("The uploaded CSV file has no transaction rows.")

    currency_code = detect_currency(raw)

    cols = list(raw.columns)
    date_col = _find_column(cols, _DATE_ALIASES)
    desc_col = _find_column(cols, _DESC_ALIASES)
    amount_col = _find_column(cols, _AMOUNT_ALIASES)
    debit_col = _find_column(cols, _DEBIT_ALIASES)
    credit_col = _find_column(cols, _CREDIT_ALIASES)

    has_signed = amount_col is not None
    has_split = debit_col is not None and credit_col is not None

    if not date_col or not desc_col or (not has_signed and not has_split):
        found = ", ".join(cols)
        raise StatementLoadError(
            "Unsupported CSV column layout. Expected either "
            "[Date, Description, Amount] or [Date, Description, Debit, Credit]. "
            f"Found columns: {found}"
        )

    dates = pd.to_datetime(raw[date_col], errors="coerce", format="mixed")
    descriptions = raw[desc_col].fillna("").astype(str).str.strip()

    if has_split:
        debits = _parse_money(raw[debit_col]).abs()
        credits = _parse_money(raw[credit_col]).abs()
        is_debit = debits.notna() & (debits > 0) & (credits.isna() | (credits == 0))
        amounts = debits.where(is_debit)
    else:
        signed = _parse_money(raw[amount_col])
        has_negatives = (signed < 0).any()
        if has_negatives:
            amounts = (-signed).where(signed < 0)
        else:
            amounts = signed.where(signed > 0)

    cleaned = pd.DataFrame(
        {
            "date": dates,
            "description": descriptions,
            "amount": amounts,
        }
    )

    cleaned = cleaned.dropna(subset=["date", "amount"])
    cleaned = cleaned[(cleaned["description"] != "") & (cleaned["amount"] > 0)]
    cleaned["amount"] = cleaned["amount"].round(2).astype("float64")
    cleaned = cleaned.sort_values("date").reset_index(drop=True)

    if cleaned.empty:
        raise StatementLoadError(
            "No valid debit transactions remained after parsing dates and dropping credits."
        )

    return cleaned, currency_code


def load_transactions(source: str | Path | IO[Any]) -> pd.DataFrame:
    """Load, validate, and clean a bank statement CSV (backwards-compatible wrapper)."""
    cleaned, _ = load_transactions_with_meta(source)
    return cleaned