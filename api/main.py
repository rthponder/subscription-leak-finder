"""Typed FastAPI service for Subscription Leak Finder v2.

Processes uploaded bank statement CSVs strictly in memory with zero disk persistence
and returns structured subscription findings, confidence scores, anomalies, and latency.

Run locally:
    pip install fastapi uvicorn python-multipart
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from detector import DEFAULT_IGNORE_KEYWORDS, detect_subscriptions, summarize_findings
from loader import StatementLoadError, load_transactions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("subscription_leak_api")

app = FastAPI(
    title="Subscription Leak Finder API",
    version="2.0.0",
    description=(
        "Zero-retention recurring subscription, price-hike, usage-creep, "
        "and forgotten-trial detection API."
    ),
)


class SubscriptionRecord(BaseModel):
    merchant: str
    cycle: str
    typical_amount: float
    latest_amount: float
    first_charge_date: str
    last_charge_date: str
    charge_count: int
    price_hike: bool
    old_price: float | None = None
    new_price: float | None = None
    forgotten_trial: bool
    monthly_cost: float
    yearly_cost: float
    confidence: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    usage_creep: bool = False
    duplicate_charges: int = 0


class SummaryMetrics(BaseModel):
    subscription_count: int
    monthly_cost: float
    yearly_cost: float
    potential_savings: float
    price_hike_count: int
    trial_count: int


class AnalyzeResponse(BaseModel):
    summary: SummaryMetrics
    findings: list[SubscriptionRecord]
    meta: dict[str, Any]


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness probe for container orchestrators and uptime checks."""
    return {"status": "ok", "version": app.version}


@app.post("/v2/analyze", response_model=AnalyzeResponse)
async def analyze_statement(
    file: UploadFile = File(..., description="Bank statement CSV file"),
    ignore_essentials: bool = Query(
        default=True,
        description="Exclude common non-subscription bills (rent, mortgage, utilities).",
    ),
    extra_ignore: str = Query(
        default="",
        description="Comma-separated merchant keywords to exclude.",
    ),
) -> AnalyzeResponse:
    """Analyze an uploaded CSV bank statement in memory and return findings."""
    t0 = time.perf_counter()

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        clean_df = load_transactions(io.BytesIO(raw_bytes))
    except StatementLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ignore_keywords: set[str] = set()
    if ignore_essentials:
        ignore_keywords.update(DEFAULT_IGNORE_KEYWORDS)
    if extra_ignore.strip():
        ignore_keywords.update(
            kw.strip().lower() for kw in extra_ignore.split(",") if kw.strip()
        )

    findings = detect_subscriptions(clean_df, ignore_keywords=ignore_keywords)
    summary = summarize_findings(findings)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    logger.info(
        "analyze_complete rows=%d subscriptions=%d latency_ms=%.2f",
        len(clean_df),
        len(findings),
        latency_ms,
    )

    return AnalyzeResponse(
        summary=SummaryMetrics(**summary),
        findings=[SubscriptionRecord(**f.to_dict()) for f in findings],
        meta={
            "debit_transactions_parsed": len(clean_df),
            "latency_ms": latency_ms,
            "retention": "none (processed strictly in memory)",
        },
    )