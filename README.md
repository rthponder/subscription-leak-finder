# Subscription Leak Finder

Find recurring subscriptions, silent price hikes, usage-based creep, forgotten free trials, and overlapping bundles in a bank statement CSV—combining a deterministic ML/statistical engine (`0.995` F1) with opt-in Gemini structured-output and tool-calling features.

**Live Demo:** [Live Demo URL]

## Problem

Recurring charges are easy to miss across a year of bank statements. Payment processors rewrite merchant descriptors (`PAYPAL *PATREON 4821`, `STRIPE*FIGMA`, `NFLX*DIGITAL 8882`), low-cost introductory trials quietly convert into full-price renewals, cloud/SaaS usage bills creep up month over month, and overlapping plans (such as multiple cloud storage or streaming services) silently drain budgets.

## Key Features

- **One-click demo mode:** Click **Load sample data** to test the full pipeline in under 5 seconds on a 12-month synthetic bank statement.
- **Hybrid merchant entity resolution (`entity_resolution.py`):** Strips payment-processor prefixes (`PAYPAL *`, `SQ *`, `STRIPE*`), reference codes, dates, and generic suffixes, then clusters unseen merchant variants using vectorized character n-gram TF-IDF cosine similarity + token-containment average-linkage clustering.
- **Statistical recurrence & changepoint engine (`time_series.py`):**
  - Detects weekly, monthly, quarterly, and annual billing cycles with continuous calibrated confidence scores (`0.0–1.0`), tolerating missed cycles and short pauses.
  - Deduplicates accidental double-billing glitches within 48 hours and surfaces them as refund alerts.
  - Runs single-split SSE changepoint search for sharp price hikes and OLS trend + $R^2$ analysis for gradual usage-based creep.
- **Semantic Category Overlap & Bundle Optimizer (`llm_helper.py`):** Uses Gemini structured JSON (`response_mime_type="application/json"`) to classify services by function and surface consolidation tips, while Python recomputes every dollar total and savings figure deterministically.
- **Tool-Calling Financial Q&A Copilot (`llm_helper.py`):** Lets users ask free-form what-if questions (*"If I cancel every hike and trial, how much do I save in 3 years?"*). Gemini invokes read-only Python tools (`get_spend_summary`, `list_subscriptions`, `simulate_cancellation`, `get_overlaps_and_anomalies`) so arithmetic is never hallucinated.
- **Production FastAPI service & CI gate (`api/main.py`, `Dockerfile`, `.github/workflows/ci.yml`):** Exposes `POST /v2/analyze` with zero-retention in-memory streaming, Pydantic schemas, and a GitHub Actions benchmark gate enforcing `F1 >= 0.90`.
- **Privacy by design:** All CSV parsing and core detection run strictly in-session in memory with zero persistence. Optional Gemini features send only aggregated subscription names, cycles, and amounts—never raw bank rows or dates—and degrade gracefully to offline deterministic fallbacks.

## Benchmark Results (`eval/benchmark.py`)

Evaluated across 20 adversarial 12-month statements (180 ground-truth subscriptions spanning standard brands, unseen processor-prefixed merchants, price hikes, forgotten trials, gradual usage creep, paused-and-resumed billing, duplicate glitches, and frequent one-off coffee/food noise):

| Metric | v1 Rule Baseline | v2 ML Engine | Delta |
| :--- | ---: | ---: | ---: |
| Subscription Detection F1 | 0.622 | **0.995** | +0.373 |
| Price Hike / Creep F1 | 0.537 | **0.992** | +0.455 |
| Forgotten Trial F1 | 0.000 | **1.000** | +1.000 |
| Unseen Processor-Prefix Recall | 0.200 | **1.000** | +0.800 |
| Gradual Usage Creep Recall | 0.050 | **1.000** | +0.950 |
| Mean / p95 Latency per Statement | 45.8 / 52.3 ms | **47.4 / 52.8 ms** | <55 ms |

## Supported CSV Formats

Upload a CSV with a header row in either layout (common column aliases such as `Transaction Date` or `Merchant` are mapped automatically):

| Layout | Required Columns | Convention |
| :--- | :--- | :--- |
| Single signed amount | `Date`, `Description`, `Amount` | Debits negative, credits positive (credits are dropped) |
| Split debit / credit | `Date`, `Description`, `Debit`, `Credit` | Positive values in `Debit` are kept; `Credit` rows are dropped |

## Project Structure

```text
subscription-leak-finder/
├── .github/workflows/ci.yml   # Runs pytest + benchmark F1 >= 0.90 gate
├── api/main.py                # FastAPI service (GET /health, POST /v2/analyze)
├── eval/
│   ├── benchmark.py           # Ground-truth evaluation suite
│   └── v1_baseline.json       # Saved v1 baseline for delta comparisons
├── tests/test_detector.py     # Unit and end-to-end pytest suite
├── app.py                     # Thin Streamlit UI, Plotly charts, CSV export
├── detector.py                # Detection orchestrator
├── entity_resolution.py       # Processor stripping + TF-IDF/token clustering
├── time_series.py             # Periodicity, SSE changepoints, OLS creep, duplicates
├── llm_helper.py              # Gemini summary, overlap optimizer, tool-calling copilot
├── loader.py                  # Multi-layout CSV parser and cleaner
├── sample_data.py             # 12-month synthetic bank statement generator
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

### Streamlit Web App

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

To enable live Gemini features locally, add `GEMINI_API_KEY = "your-key"` to `.streamlit/secrets.toml` (gitignored) or export `GEMINI_API_KEY` in your shell. All features also run offline via deterministic fallbacks when no key is set.

### FastAPI Service & Docker

```bash
pip install fastapi uvicorn python-multipart
uvicorn api.main:app --reload --port 8000
# Interactive Swagger UI: http://localhost:8000/docs
```

```bash
docker build -t subscription-leak-finder .
docker run -p 8000:8000 subscription-leak-finder
```

### Tests & Benchmark

```bash
python -m pytest -v
PYTHONPATH=. python eval/benchmark.py --runs 20 --compare eval/v1_baseline.json --min-f1 0.90
```

## AI-Assistance & Third-Party Disclosure

- **Open-source libraries:** `streamlit`, `pandas`, `numpy`, `plotly`, `rapidfuzz`, `faker`, `pytest`, `google-genai`, `fastapi`, `uvicorn`, and `pydantic`.
- **AI models used in-app:** Google Gemini (`gemini-3.5-flash-lite`) via the `google-genai` SDK for opt-in plain-language summaries, structured JSON category overlap classification, and tool-calling Q&A over deterministic Python calculators.
- **Synthetic data:** All sample and benchmark bank statements are synthetically generated (`sample_data.py`, `eval/benchmark.py`)—no real bank statements or personal financial data are stored or included.
- **Development assistance:** Gemini was used to assist with architecture scaffolding, test/benchmark generation, and documentation review; all code, benchmarks, and deployments were verified locally and in CI.