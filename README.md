# Subscription Leak Finder



Upload a bank statement CSV to spot recurring subscriptions, quiet price rises, creeping bills, forgotten free trials, and overlapping services, all in your browser with no bank login and nothing stored.


## Why I built this

Most people only realise a free trial has turned into a paid subscription months after the fact. Bank statements make this harder than it needs to be: the same company often appears under slightly different labels each month (`NFLX*DIGITAL 8882` one month, `Netflix Inc` the next), small price rises blend into everyday spending, and most existing trackers ask for your online banking login.

I built Subscription Leak Finder for the [Global FinTech Hackathon 2026](https://global-fintech-2026.devpost.com). It takes a plain bank statement CSV, cleans it up in seconds, and shows you where your recurring money is going without saving a single row of your data.

## What it does

- **One-click sample mode:** Click **Load sample data** to try the full app straight away on a realistic 12-month synthetic statement.
- **Multi-currency support:** Automatically recognises eight common currencies (`USD`, `INR`, `EUR`, `GBP`, `CAD`, `AUD`, `JPY`, `SGD`) from your file, with a manual switch in the sidebar.
- **Messy merchant matching:** Strips away payment gateway prefixes (`PAYPAL *`, `SQ *`, `STRIPE*`), reference numbers, dates, and extra labels, then groups similar names together so charges from the same service are never split apart.
- **Timing, price rises, and quirks:** Spots weekly, monthly, quarterly, and annual subscriptions, tolerates the occasional missed payment or brief pause, separates accidental 48-hour double charges, and flags both sudden price hikes and bills that creep steadily upwards.
- **Live `Cancel?` simulator and calendar reminders:** Tick `Cancel?` beside any service to see your monthly, yearly, and 3-year savings update live, then export a clean CSV or a calendar file (`.ics`) with 3-day advance renewal reminders.
- **Optional AI helpers:** Everything above works completely offline. If you opt in, Gemini groups your services by purpose to spot overlapping plans (such as paying for two cloud storage providers), writes a plain-English summary with cancellation tips, and answers follow-up questions using exact figures calculated by Python code.
- **Privacy by design:** Your CSV is processed strictly in memory and never saved to disk. Optional AI features only ever see the summarised list of detected service names and totals, never your raw bank rows or dates.

## Accuracy check (`eval/benchmark.py`)

To make sure every change genuinely improved results, the detector is tested against 20 realistic synthetic statements covering 180 tricky subscriptions (including unfamiliar merchant names, sudden price rises, creeping bills, paused plans, double charges, and everyday coffee or grocery noise):

| Benchmark check (20 test statements) | First version | Current version |
| :--- | ---: | ---: |
| Overall subscription accuracy | 62.2% | **99.5%** |
| Price hike and creep accuracy | 53.7% | **99.2%** |
| Forgotten trial accuracy | 0.0% | **100.0%** |
| Unfamiliar merchant names caught | 20.0% | **100.0%** |
| Slowly creeping bills caught | 5.0% | **100.0%** |
| Typical processing time per statement | 46 ms | **47 ms** |

## Supported CSV formats

Upload any CSV with a header row in either of these layouts (common column names such as `Transaction Date`, `Merchant`, or `Narration` are recognised automatically):

| Layout | Required columns | How amounts are read |
| :--- | :--- | :--- |
| Single amount column | `Date`, `Description`, `Amount` | Expenses negative, refunds and deposits positive (refunds are ignored) |
| Separate debit and credit columns | `Date`, `Description`, `Debit`, `Credit` | Positive entries in `Debit` are kept; `Credit` rows are ignored |

## Project layout

```text
subscription-leak-finder/
├── .github/workflows/ci.yml   # Automated GitHub checks on every push
├── api/main.py                # Optional web API (FastAPI) for programmatic use
├── eval/
│   ├── benchmark.py           # 20-statement accuracy test suite
│   └── v1_baseline.json       # Saved first-version results for comparison
├── tests/test_detector.py     # Automated unit tests
├── app.py                     # Streamlit web interface, charts, and exports
├── detector.py                # Coordinates merchant grouping and pattern checks
├── entity_resolution.py       # Cleans and groups messy merchant names
├── time_series.py             # Checks billing rhythms, price rises, creep, and duplicates
├── llm_helper.py              # Optional Gemini summaries, overlap checks, and Q&A
├── loader.py                  # Reads CSV layouts and detects currency
├── sample_data.py             # Builds realistic 12-month synthetic statements
├── Dockerfile                 # Container setup for the web API
├── requirements.txt
└── README.md
```

## Running locally

### Web app (Streamlit)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

To enable the optional Gemini features locally, add `GEMINI_API_KEY = "your-key"` to `.streamlit/secrets.toml` (kept out of Git) or set `GEMINI_API_KEY` in your terminal. If no key is set, the app still works offline using built-in fallbacks.

### Web API and Docker (optional)

```bash
pip install fastapi uvicorn python-multipart
uvicorn api.main:app --reload --port 8000
# Try it in your browser at http://localhost:8000/docs
```

```bash
docker build -t subscription-leak-finder .
docker run -p 8000:8000 subscription-leak-finder
```

### Running the tests and accuracy check

```bash
python -m pytest -v
PYTHONPATH=. python eval/benchmark.py --runs 20 --compare eval/v1_baseline.json --min-f1 0.90
```

## AI-assistance and third-party disclosure

- **Open-source tools:** Python, Streamlit, pandas, NumPy, Plotly, RapidFuzz, Faker, pytest, FastAPI, Pydantic, Uvicorn, Docker, and GitHub Actions.
- **In-app AI model:** Google Gemini (`gemini-3.5-flash-lite`) via the official Google GenAI SDK for optional summaries, category overlap grouping, and interactive Q&A backed by ordinary Python calculations.
- **Data:** All sample and test bank statements are synthetically generated by `sample_data.py` and `eval/benchmark.py`; no real bank data is stored or included.
- **Development assistance:** Gemini assisted with code scaffolding, test design, and documentation review; all logic, accuracy checks, automated tests, and deployments were run and verified locally.