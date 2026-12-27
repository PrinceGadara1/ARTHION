# ARTHION

A local equity research app for NSE NIFTY 50 stocks. It pulls daily prices, fundamentals, macro series, FII/DII flows, and financial news, runs ML and NLP pipelines on a schedule, and serves everything through a FastAPI backend and a Next.js 16 web app.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving%20%2B%20WS-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-16%20%7C%20React%2019-000000?logo=next.js&logoColor=white)](https://nextjs.org/)
[![TimescaleDB](https://img.shields.io/badge/TimescaleDB-PG16-FDB515?logo=postgresql&logoColor=black)](https://www.timescaledata.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-7.0-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Redis](https://img.shields.io/badge/Redis-7.4-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Airflow](https://img.shields.io/badge/Airflow-3.2.2-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org/)
[![Docker](https://img.shields.io/badge/Docker%20Compose-Local%20Stack-2496ED?logo=docker&logoColor=white)](./docker-compose.yml)

> **Educational & local only.** This project is deliberately not deployed publicly to stay in line with SEBI rules and guidelines. It is not investment advice and uses delayed/free data (`yfinance` and public RSS feeds).

<img src="docs/screenshots/markets-overview.png" alt="ARTHION Markets Overview" width="100%" />

---

## Table of Contents

- [What it does](#what-it-does)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Quantitative ML, NLP & RAG Evaluation](#quantitative-ml-nlp--rag-evaluation)
- [Key engineering details](#key-engineering-details)
- [Run locally](#run-locally)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Docs](#docs)

---

## What it does

- **Daily data pipelines (Airflow 3.2):** Fetches NIFTY 50 OHLCV, weekly fundamentals, FII/DII flows, macro series (`S&P 500`, `India VIX`, `USD/INR`, `Brent`), and news from 5 RSS feeds. Skips NSE holidays and isolates optional tasks so a flaky feed never breaks price ingestion.
- **Signals, risk & SHAP:** Generates 5-day `BUY` / `HOLD` / `SELL` calls with a calibrated LightGBM model, a 0–100 composite risk score, and top-3 SHAP explanations in plain English.
- **News sentiment & grounded AI summaries:** Scores headlines with FinBERT (compared against VADER), indexes them in ChromaDB (`bge-base-en-v1.5`), and generates cited stock summaries via Gemini that fail closed if numbers don't match the input context.
- **Live updates, watchlist & alerts:** Streams delayed quotes over WebSocket (`price` pub/sub in Redis), syncs a personal watchlist, and sends one-shot price alerts via Web Push.
- **Fast, accessible web UI:** Next.js 16 + React 19 with interactive TradingView `lightweight-charts` candlesticks, a URL-synced virtualized screener, a NIFTY macro/treemap page, and dark/light themes.

---

## Screenshots

| Stock Chart (`RELIANCE`) | Signal, SHAP & AI Summary |
|---|---|
| <img src="docs/screenshots/stock-chart.png" alt="RELIANCE Candlestick Chart" /> | <img src="docs/screenshots/stock-signal-ai.png" alt="RELIANCE Signal, SHAP and AI Summary" /> |

| Equity Screener | NIFTY 50 Forecast, Macro & Treemap |
|---|---|
| <img src="docs/screenshots/screener.png" alt="NIFTY 50 Screener" /> | <img src="docs/screenshots/nifty-forecast.png" alt="NIFTY 50 Forecast and Treemap" /> |

<details>
<summary><b>More screenshots (light mode, news & fundamentals)</b></summary>
<br />

| Light Mode | News, Fundamentals & Peers |
|---|---|
| <img src="docs/screenshots/markets-light.png" alt="Markets Overview Light Mode" /> | <img src="docs/screenshots/stock-news-fundamentals.png" alt="News Feed, Fundamentals and Similar Companies" /> |

</details>

---

## Architecture

```mermaid
flowchart LR
    Browser["Browser<br/>(Next.js UI + Push SW)"]
    Next["Next.js 16<br/>SSR + BFF /api/*"]
    API["FastAPI<br/>32 REST + WS /ws/prices"]
    Pub["stream-prices<br/>(15s poll)"]
    Alert["check-alerts<br/>(60s poll + Web Push)"]
    AF["Airflow 3.2<br/>08:30 & 16:15 IST"]

    TS[("TimescaleDB<br/>(PG16)")]
    MG[("MongoDB 7")]
    RD[("Redis 7")]
    CH[("ChromaDB")]

    Browser -- "HTTP" --> Next
    Browser -. "WS ?ticket=" .-> API
    Next -- "httpOnly JWT" --> API

    API --> TS & MG & RD
    API -. "on-demand" .-> CH
    Pub --> RD
    RD -- "pub/sub" --> API
    Alert --> TS & RD
    AF --> TS & MG & RD & CH
```

| Store | What lives there |
|---|---|
| **TimescaleDB (PG16)** | OHLCV hypertable, indicators, fundamentals, sentiment, FII/DII, macro, predictions, signals, LLM analyses, users, watchlists, alerts & push subscriptions (`14` Alembic migrations) |
| **MongoDB 7** | Deduplicated RSS news articles (unique on `url`) with VADER and FinBERT scores |
| **Redis 7** | Cached API responses, live price pub/sub, rate-limit counters, daily quotas, JWT blacklist/refresh tokens, and single-use WS tickets |
| **ChromaDB** | Local `news_chunks` vector store for ticker- and date-filtered retrieval |

---

## Quantitative ML, NLP & RAG Evaluation

I built this to test ML ideas honestly against simple baselines—not to produce a flashy backtest.

### 1. News Sentiment — FinBERT vs VADER
Source: [`reports/sentiment_eval.json`](reports/sentiment_eval.json) (`n = 31` labeled headlines: `6` pos, `24` neu, `1` neg).

| Model | Correct | Accuracy (95% CI) | Macro-F1 |
|---|---:|---|---:|
| **FinBERT (`ProsusAI/finbert`)** | 27 / 31 | **87.1%** [71.1%, 94.9%] | **0.702** |
| VADER | 7 / 31 | 22.6% [11.4%, 39.8%] | 0.349 |

With `n = 31`, confidence intervals are wide, but VADER mislabels `22/24` neutral headlines as positive while FinBERT gets `23/24` right.

### 2. Next-Day Stock Forecasting — XGBoost vs PriceLSTM
Source: [`reports/forecasting/comparison.md`](reports/forecasting/comparison.md) (walk-forward, `1,000d` train window, `1d` gap, Top-10 daily equal-weight at `10 bps/side`).

| Window | Model | Dir Acc (95% CI) | Net Ann Ret | Turnover |
|---|---|---|---:|---:|
| Test `2022–24` (`N = 35,453`) | Always-Up | 51.46% [49.92%, 53.06%] | — | — |
| Test `2022–24` | XGBoost | 51.67% [50.18%, 53.11%] | -15.12% | 134.72% |
| Test `2022–24` | PriceLSTM (`seq=30`) | 50.30% [49.23%, 51.35%] | 4.63% | 59.70% |
| Test `2022–24` | **EW-50 / NIFTY B&H** | — | **15.70% / 10.66%** | 0.24% / 0.14% |
| Holdout `2025–26` (`N = 22,536`) | Always-Up | 49.20% [47.19%, 51.35%] | — | — |
| Holdout `2025–26` | XGBoost | 49.23% [47.26%, 51.30%] | -16.73% | 107.57% |
| Holdout `2025–26` | PriceLSTM (`seq=30`) | 49.86% [48.54%, 51.25%] | -1.50% | 56.96% |
| Holdout `2025–26` | **EW-50 / NIFTY B&H** | — | **7.72% / 5.15%** | 1.97% / 0.21% |

Neither model beat a coin flip on the 2025–2026 holdout, and `57–135%` daily turnover erased gross returns (`19–22%` in test, `9–14%` in holdout). That pushed me to a longer 5-day signal horizon and an index-level macro model.

<img src="docs/assets/equity-curves.png" alt="Net Equity Curves (10 bps/side)" width="100%" />

### 3. 5-Day Signals, Risk Score & SHAP
Sources: [`baseline_val.md`](reports/signals/baseline_val.md), [`tuning.md`](reports/signals/tuning.md), [`signal_summary.md`](reports/signals/signal_summary.md), [`risk_snapshot.md`](reports/signals/risk_snapshot.md), [`ohlcv_scan.md`](reports/signals/ohlcv_scan.md).

- **Setup:** 3-class LightGBM (`SELL < -2%`, `HOLD`, `BUY > +2%` over 5 trading days) on `30` causal features (fundamentals excluded—not point-in-time).
- **Data cleaning & tuning:** Removing `4` bad `TECHM` reversal bars (`+100%` / `-50%`) out of `117,477` rows fixed its risk score from `82.73` (`High`) to `40.96` (`Medium`). On 2022 validation (`N = 11,523`), balanced LightGBM beat baselines (`0.3516` Macro-F1 vs trend rule `0.2984` and Always-HOLD `0.1992`). Optuna (`40` trials, `5d` embargo, `<= 2021-12-31`) gained only `+0.0099` (`0.3719` vs `0.3620`), inside fold noise (`std = 0.0255`).

| Year | Rows | SELL / BUY % | Collapse | Macro-F1 (Always-HOLD) | Rank-IC (95% CI) | Q5–Q1 | BUY–SELL |
|---|---:|---|---|---|---:|---:|---:|
| 2023 | 11,760 | 38.4% / 48.2% | PASS | 0.2894 (0.2347) | -0.0104 [-0.0292, +0.0091] | +0.001% | -0.052% |
| 2024 | 11,808 | 0.0% / 76.5% | FAIL | 0.2528 (0.2138) | +0.0104 [-0.0173, +0.0368] | +0.184% | n/a |
| 2025 | 11,952 | 16.6% / 35.0% | PASS | 0.4082 (0.2344) | **+0.0494** [+0.0258, +0.0741] | **+0.329%** | +0.052% |
| 2026 | 10,715 | 1.8% / 18.5% | FAIL | 0.3034 (0.2129) | +0.0158 [-0.0081, +0.0394] | **+0.239%** | +0.216% |

- **Risk snapshot (`2026-12-09`, `49` scored, `0` Unknown):** `High = 8`, `Medium = 35`, `Low = 6` (highest: `TMPV 84.28`, `ADANIENT 79.57`; lowest: `SUNPHARMA 19.58`, `CIPLA 22.21`).

| Global SHAP | `RELIANCE` Waterfall |
|---|---|
| <img src="docs/assets/shap-global.png" alt="Global LightGBM SHAP Importance" /> | <img src="docs/assets/shap-waterfall-reliance.png" alt="RELIANCE SHAP Waterfall" /> |

### 4. NIFTY 50 Pre-Market Direction (`2019–2026`, `N = 1,957`)
Source: [`reports/nifty/nifty_eval.md`](reports/nifty/nifty_eval.md) (`17` point-in-time features predicted at `08:30 IST`: Indian data `<= T-1`, US/FX/commodities `< T`).

| Model | Accuracy | Bal Acc | ROC-AUC | Brier | Edge vs Always-Up (95% CI) |
|---|---:|---:|---:|---:|---|
| **XGBoost (calibrated)** | **0.5856** | **0.5735** | 0.5979 | 0.2440 | **+4.70%** [+2.09%, +7.15%] |
| Logistic Regression | 0.5841 | 0.5727 | **0.6041** | **0.2407** | +4.55% [+1.89%, +7.36%] |
| Previous-Day | 0.5462 | 0.5435 | 0.5435 | 0.2479 | +0.77% [-2.10%, +3.83%] |
| Always-Up | 0.5386 | 0.5000 | 0.4832 | 0.2487 | 0.00% |

Calibration ECE is `0.0437`. Top-3 SHAP drivers: `spx_ret_1d` (`0.26810`), `fii_z_5d` (`0.07626`), `dii_z_5d` (`0.02811`). Edge varies by year (`+14.92%` in 2022 vs `+0.80%` in 2025) and matches Logistic Regression closely, pointing mostly to an overnight S&P 500 + flow effect.

### 5. RAG Retrieval Benchmark
Source: [`reports/rag/retrieval_benchmark.md`](reports/rag/retrieval_benchmark.md) (`BAAI/bge-base-en-v1.5`, Chroma cosine, `42` articles, `30` queries).

| Config | Recall@1 | Recall@5 | Recall@10 | MRR | Median Latency |
|---|---:|---:|---:|---:|---:|
| `128 / 16` · `headline_only` | 0.500 | 0.700 | 0.833 | 0.620 | 78.7 ms |
| `512 / 50` · `headline+summary` *(selected)* | **0.533** | 0.700 | 0.783 | **0.638** | 84.0 ms |

Short RSS texts (`<= 191` tokens; `76.2%` empty summaries in the audited snapshot) collapse all chunk sizes to 1 chunk per article; differences under `0.08` are within noise on `30` queries.

<details>
<summary><b>Extra charts (sentiment confusion matrix & yearly accuracy)</b></summary>
<br />

<img src="docs/assets/sentiment-confusion-matrix.png" alt="Sentiment Confusion Matrices" width="80%" />

<img src="docs/assets/forecasting-accuracy-by-year.png" alt="Directional Accuracy by Year" width="80%" />

</details>

---

## Key engineering details

- **No look-ahead bias:** Features only use data available as of `ds 15:30 IST` (or `< T` for the `08:30 IST` NIFTY model). `shift(-h)` lives only inside target builders, with a `5d` embargo on signal splits.
- **Airflow fault isolation:** `nse_daily_pipeline` (`16:15 IST`) and `nifty_premarket` (`08:30 IST`) hand off Parquet/JSON file paths, use idempotent UPSERTs, and warn instead of crashing when optional branches (news, FII/DII, LLM) fail.
- **Auth & WebSocket safety:** Passwords use `bcrypt` (12 rounds, `>72`-byte guard). JWTs live only in httpOnly cookies behind Next.js BFF routes with `Origin` checks, Redis blacklisting, single-use refresh rotation (`GETDEL`), and single-use `30 s` WebSocket tickets. Rate limits: `100/min` general, `10/min` login, `5/min` register, `50/day` free signal quota, `5/hr` premium AI analysis.
- **Grounded LLM outputs:** Gemini receives the pre-computed quant signal and retrieved chunks, can't change the signal stance, and gets checked with Pydantic + numeric/citation grounding before anything is saved.
- **Tests & checks:** `554` passing pytest tests (`30` skipped, `1` slow deselected) and `145` passing Vitest tests (`23` files). Mobile Lighthouse scored `94–100` Perf and `100` A11y/Best Practices across all 6 main routes (details in [`docs/STEP_4_3_WATCHLIST_ALERTS.md`](docs/STEP_4_3_WATCHLIST_ALERTS.md)). A 100-user Locust WebSocket run had `0 / 2,245` failures with `22 ms` p50 connect latency ([`docs/STEP_3_2_AUTH_STREAMING.md`](docs/STEP_3_2_AUTH_STREAMING.md)).
- **Push-only service worker:** `frontend/public/sw.js` handles only `push` and `notificationclick`—no `fetch` interception or offline cache (enforced by tests).

---

## Run locally

**Requirements:** Docker & Compose v2, Python 3.11+, Node.js `>= 20.9`.

```bash
# 1. Env setup (set a random JWT_SECRET >= 32 chars in .env)
cp .env.example .env
python3 -c "import secrets; print('JWT_SECRET=' + secrets.token_hex(32))"

# 2. Start databases & Airflow (TimescaleDB :5433, Mongo :27018, Redis :6379, Airflow :8080)
docker compose up -d

# 3. Python deps (CPU-only PyTorch avoids CUDA wheels) & migrations
python3.11 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-ml.txt -r requirements-api.txt
alembic upgrade head
python main.py gen-vapid   # optional: for Web Push alerts

# 4. Run API, live price stream, and alert worker (separate terminals)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
python main.py stream-prices --interval 15 --always   # drop --always during 09:15–15:30 IST
python main.py check-alerts --interval 60 --always

# 5. Start the frontend (http://localhost:3000)
cd frontend && cp .env.local.example .env.local
npm ci && npm run dev
```

> A fresh clone starts with empty databases. Use the Airflow UI (`http://localhost:8080`) or `python main.py` commands (`load-db`, `load-fundamentals`, `load-fii-dii`, `load-macro`, `score-news`, `index-news`, `generate-signals`, `predict-nifty`, `analyze-all`) to populate data. Interactive API docs live at `http://localhost:8000/docs` (`32` REST routes + `WS /ws/prices`; `21` CLI commands total).

```bash
# Upgrade a user to premium tier (takes effect immediately)
python main.py set-tier --email you@example.com --tier premium

# Tests & health checks
.venv/bin/pytest -q -m "not slow"
cd frontend && npm test
bash scripts/stack_health.sh && bash scripts/api_smoke.sh
python main.py data-status
```

---

## Project structure

```text
ARTHION/
├── config/          # settings.py, nse_holidays.py
├── dags/            # Airflow 3.2 DAGs (nse_daily_pipeline, nifty_premarket)
├── docker/          # Airflow Dockerfile (CPU-only PyTorch)
├── migrations/      # 14 Alembic migrations
├── src/             # ingestion, database, analytics, nlp, forecasting, signals,
│                    # rag, llm, nifty, auth, streaming, alerts, api, sync, utils
├── frontend/        # Next.js 16 (App Router, BFF routes, components, tests)
├── loadtest/        # Locust WebSocket/REST load test
├── scripts/         # stack_health.sh, api_smoke.sh
├── tests/           # 70 pytest files
├── reports/         # Evaluation markdown/JSON outputs
└── docs/            # Detailed notes, runbook, screenshots & charts
```

---

## Known limitations

- **Survivorship bias:** Backtests used a fixed NIFTY 50 list (later synced to NSE's official list, with `TATAMOTORS → TMPV` starting `2025-10-14`).
- **Historical gaps:** Training for the 5-day model had an `842`-day FII/DII gap (`2023-07-17` to `2026-10-08`) and no historical sentiment rows; trees leaned on those missing-data/calendar splits, so SHAP explanations filter them and add a footnote when their share is `>= 25%`.
- **Fundamentals aren't point-in-time:** Only the latest snapshot is stored, so valuation ratios are excluded from training and tagged `point_in_time=False` in LLM prompts.
- **Delayed quotes:** Quotes come from polling `yfinance` every `15 s`, not an exchange feed.

---

## Docs

- [Pipeline runbook](docs/PIPELINE_RUNBOOK.md)
- [Forecasting (XGBoost & PriceLSTM)](docs/STEP_2_2_FORECASTING.md)
- [Signals, risk & SHAP](docs/STEP_2_3_SIGNALS.md)
- [RAG, LLM & NIFTY forecast](docs/STEP_2_4_RAG.md)
- [Auth, tiers & WebSocket streaming](docs/STEP_3_2_AUTH_STREAMING.md)
- [Frontend — shell & Markets](docs/STEP_4_1_FRONTEND.md) · [Stock, Screener & NIFTY](docs/STEP_4_2_FRONTEND.md) · [Watchlist & Alerts](docs/STEP_4_3_WATCHLIST_ALERTS.md)
