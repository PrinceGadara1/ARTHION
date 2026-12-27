<div align="center">

# ARTHION

### *Beyond Data. Into Intelligence.*

**Full-stack AI equity research, quantitative analytics, and predictive market intelligence platform for NSE NIFTY 50 equities.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving%20%2B%20WS-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-16%20%7C%20React%2019-000000?logo=next.js&logoColor=white)](https://nextjs.org/)
[![TimescaleDB](https://img.shields.io/badge/TimescaleDB-PG16-FDB515?logo=postgresql&logoColor=black)](https://www.timescaledata.com/)
[![MongoDB](https://img.shields.io/badge/MongoDB-7.0-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![Redis](https://img.shields.io/badge/Redis-7.4-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Airflow](https://img.shields.io/badge/Airflow-3.2.2-017CEE?logo=apacheairflow&logoColor=white)](https://airflow.apache.org/)
[![Docker](https://img.shields.io/badge/Docker%20Compose-Local%20Stack-2496ED?logo=docker&logoColor=white)](./docker-compose.yml)

[Overview](#overview) · [Screenshots](#screenshots) · [Architecture](#architecture) · [ML & RAG Benchmarks](#quantitative-ml-nlp--rag-evaluation) · [Security](#security-auth--real-time-streaming) · [API & CLI](#api-surface--cli) · [Quick Start](#quick-start)

<br />

<img src="docs/screenshots/markets-overview.png" alt="ARTHION Markets Overview (Dark Mode)" width="100%" />

<sub><em>ARTHION Markets Overview (dark mode, “Ink & Saffron” theme): live NIFTY 50 & SENSEX benchmark cards, market breadth bar, 15-sector cap-weighted heatmap, and top gainers/losers. Screenshot uses a masked demo email.</em></sub>

</div>

---

## Overview

**ARTHION** (repository `PrinceGadara1/StockX`) is an end-to-end local equity research platform for Indian markets spanning data engineering, multi-store persistence, NLP sentiment scoring, walk-forward ML forecasting, calibrated 5-day signal generation with SHAP explainability, grounded RAG + LLM analysis, real-time WebSocket streaming, price alerts with Web Push notifications, and a Next.js 16 web interface.

> **Educational & regulatory disclaimer:** Educational project intended for **local use only**—deliberately **not publicly deployed** out of respect for SEBI regulations and guidelines. Not investment advice. Not SEBI registered. Market data comes from delayed/free sources (`yfinance`, public RSS feeds) and may be delayed, incomplete, or inaccurate.

### Engineering Highlights

- **Strict temporal hygiene & honest evaluation:** Every feature pipeline enforces point-in-time causality (no look-ahead bias, `shift(-h)` isolated strictly to target modules, purged chronological splits with `5d` embargo). Reports explicitly document where ML models *do not* beat passive baselines after transaction costs—rather than cherry-picking backtests.
- **Fault-isolated Airflow 3.2 orchestration:** Two scheduled TaskFlow DAGs (`nse_daily_pipeline` at `16:15 IST`, `nifty_premarket` at `08:30 IST`) pass Parquet/JSON staging paths (never DataFrames), validate data before storage, short-circuit on NSE holidays, and isolate optional stages (news, fundamentals, FII/DII, macro, LLM narratives) so transient upstream outages never corrupt core OHLCV ingestion.
- **Multi-store data architecture:** PostgreSQL 16 + TimescaleDB (14 Alembic migrations, OHLCV hypertable, signals, predictions, fundamentals, macro, users, watchlists, alerts), MongoDB 7 (deduplicated news + VADER/FinBERT scores), Redis 7 (caching, pub/sub ticks, rate limiting, JWT revocation, single-use refresh & WS tickets), and ChromaDB (`news_chunks` vector index).
- **Grounded, fail-closed RAG + LLM layer:** Retrieves ticker- and time-filtered news via `BAAI/bge-base-en-v1.5` embeddings, supplies pre-computed quant signals and risk ratings, enforces numeric grounding and citation checks via Pydantic validators, appends `SEBI_DISCLAIMER` in code, and fails closed (`status='failed'`) if validation fails.
- **Zero-token-in-browser security boundary:** Browser never calls FastAPI REST endpoints directly. Next.js 16 Server Components and BFF Route Handlers manage httpOnly JWT cookies, `Origin` checks on mutations, single-use refresh token rotation (`GETDEL`), single-use 30-second WebSocket tickets, and per-IP auth rate limiting.
- **Local-first reproducible stack:** `docker-compose.yml` runs TimescaleDB, MongoDB, Redis, isolated Airflow metadata DB, and Airflow 3.2 locally (using CPU-only PyTorch wheels in Docker/Python envs without CUDA bloat), while keeping all public deployment files removed in line with SEBI compliance.

---

## Screenshots

### Theme System — Dark (“Ink”) & Light (“Newsprint”)

| Dark Mode (default) | Light Mode |
|---|---|
| <img src="docs/screenshots/markets-overview.png" alt="Markets Overview Dark Mode" /> | <img src="docs/screenshots/markets-light.png" alt="Markets Overview Light Mode" /> |

<sub><em>Space-separated RGB design tokens (`globals.css`), `Geist` + `Geist Mono` (`tabular-nums`) + `Instrument Serif`, subtle film-grain & mood-tinted aurora background, accessible keyboard navigation, and `prefers-reduced-motion` support.</em></sub>

### Stock Detail — Interactive Charting, Quant Signal, SHAP & Grounded AI Analysis (`/stocks/RELIANCE`)

<img src="docs/screenshots/stock-chart.png" alt="RELIANCE Candlestick Chart with MA, MACD, RSI" width="100%" />

<sub><em>`lightweight-charts` v5 candlestick chart with volume histogram, toggleable MA20/MA50/MA200 overlays, MACD & RSI sub-panes, watchlist star, and “Set alert” modal trigger. Live ticks update incrementally via `series.update()` without resetting the user’s zoom/pan range.</em></sub>

<img src="docs/screenshots/stock-signal-ai.png" alt="RELIANCE Signal Card, SHAP Waterfall and Grounded AI Analysis" width="100%" />

<sub><em>Top: Calibrated 5-day LightGBM verdict (`prior_temp` lift rule), composite risk score (`Medium Risk 42.1`), class probabilities, filtered top-3 SHAP waterfall, and missing-data footnote. Bottom: Grounded RAG + `gemini-3.5-flash-lite` narrative with cited articles (`[A1]`, `[A2]`), key risks, and appended disclaimer. Note: live screenshot shows the `2026-12-23` signal alongside the latest cached `2026-12-22` LLM narrative.</em></sub>

<img src="docs/screenshots/stock-news-fundamentals.png" alt="RELIANCE News Feed, Fundamentals and Similar Companies" width="100%" />

<sub><em>FinBERT-scored news feed with sentiment filter tabs, fundamental snapshot (`P/E`, `P/B`, `ROE`, `D/E`, `Revenue growth`, `Market cap`), 52-week price range bar, and 1-year return-correlated peers.</em></sub>

### Multi-Filter Stock Screener (`/screener`)

<img src="docs/screenshots/screener.png" alt="NIFTY 50 Equity Screener" width="100%" />

<sub><em>URL-serialized filters (every filter & sort lives in query params for shareable links and flash-free SSR), `@tanstack/react-table` v9 + `@tanstack/react-virtual` fixed-height rows, signal/risk/cap/sector/sentiment-trend chips, and dual-handle P/E slider.</em></sub>

### NIFTY 50 Pre-Market Forecast, Macro Flows & Market-Cap Treemap (`/nifty`)

<img src="docs/screenshots/nifty-forecast.png" alt="NIFTY 50 Forecast, Macro Charts, FII/DII Flows and Treemap" width="100%" />

<sub><em>XGBoost ensemble next-day direction hero (`P(UP)` gauge + explicit `±1 std` spread caveat), top-3 SHAP drivers, grounded `gemini-3.5-flash-lite` outlook, lazy-loaded Recharts 30-session macro sparklines (`S&P 500`, `India VIX`, `USD/INR`, `Brent`), 10-session FII/DII institutional cash flows, and `d3-hierarchy` squarified NIFTY 50 treemap.</em></sub>

### Infrastructure Health Monitor (`/status`)

<img src="docs/screenshots/system-status.png" alt="ARTHION System Health Status" width="100%" />

<sub><em>Server-rendered backing-store connectivity check routed through Next.js → FastAPI `GET /api/v1/health`.</em></sub>

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["Browser Client (localhost:3000)"]
        UI["Next.js App UI<br/>(React 19 + Lightweight Charts + Recharts)"]
        SW["Push-Only Service Worker<br/>(public/sw.js)"]
    end

    subgraph App["Local Application Processes"]
        Next["Next.js 16 App<br/>SSR + BFF /api/* (httpOnly JWT)"]
        API["FastAPI + PriceHub<br/>32 REST Routes + WS /ws/prices (:8000)"]
        Pub["Price Publisher<br/>stream-prices (15s poll)"]
        Alert["Alert Worker<br/>check-alerts (60s poll + Web Push)"]
    end

    subgraph Orch["Airflow 3.2.2 (LocalExecutor)"]
        DAG1["nse_daily_pipeline<br/>16:15 IST Mon-Fri"]
        DAG2["nifty_premarket<br/>08:30 IST Mon-Fri"]
        AFDB[("airflow-db<br/>Postgres 16")]
    end

    subgraph Stores["Data & Vector Stores"]
        TS[("TimescaleDB<br/>PG16 Hypertables + Tables")]
        MG[("MongoDB 7.0<br/>news_articles")]
        RD[("Redis 7.4<br/>Cache · Pub/Sub · JWT · Quotas")]
        CH[("ChromaDB<br/>news_chunks (bge-base)")]
    end

    subgraph Ext["External Sources"]
        YF["yfinance & NSE<br/>OHLCV · Index · FII/DII · Macro"]
        RSS["5 Financial RSS Feeds"]
        LLM["Gemini API<br/>(gemini-3.5-flash-lite)"]
    end

    UI -- "HTTP" --> Next
    UI -. "WS /ws/prices?ticket=..." .-> API
    Next -- "Server-side HTTP (API_BASE_URL)" --> API

    API --> TS
    API --> MG
    API --> RD
    API -. "On-demand RAG/LLM" .-> CH
    API -. "On-demand LLM" .-> LLM

    Pub -- "PUBLISH prices:* / SET price:*" --> RD
    Pub --> YF
    RD -- "psubscribe prices:*" --> API
    Alert --> TS
    Alert --> RD
    Alert -- "VAPID Web Push" --> SW

    DAG1 --> TS
    DAG1 --> MG
    DAG1 --> RD
    DAG1 --> CH
    DAG1 --> LLM
    DAG1 --> YF
    DAG1 --> RSS

    DAG2 --> TS
    DAG2 --> LLM
    DAG2 --> YF
    DAG1 -.-> AFDB
    DAG2 -.-> AFDB
```

### Data Storage & Schema (`migrations/versions/0001`–`0014`)

| Store | Tables / Collections / Keys | Purpose |
|---|---|---|
| **TimescaleDB (PG16)** | `ohlcv` (hypertable), `technical_indicators`, `fundamentals` (incl. `revenue_growth`), `daily_sentiment`, `fii_dii_flows`, `macro_daily`, `price_predictions`, `trading_signals`, `stock_analysis`, `nifty_predictions`, `users`, `watchlist_items`, `price_alerts` (incl. `attempts`), `push_subscriptions` + continuous aggregates (`0002`) | Primary analytical, ML prediction, and relational user/alert storage (14 Alembic migrations) |
| **MongoDB 7.0** | `news_articles` (unique index on `url`) | Raw RSS financial articles, ticker arrays, and nested VADER + FinBERT sentiment objects |
| **Redis 7.4** | `price:{SYMBOL}`, `prices:{SYMBOL}` (pub/sub), `index:NIFTY50`, `screener:universe`, `nifty:macro`, `refresh:{jti}`, `bl:{jti}`, `quota:{uid}:{YYYYMMDD}`, `rl:{ip}:{window}`, `rl_analysis:user:{id}:{window}`, `wsticket:{ticket}` | Ephemeral caching, live tick fan-out, JWT revocation/rotation, single-use WS tickets, rate limits, and IST daily quotas |
| **ChromaDB** | `news_chunks` (cosine similarity, `BAAI/bge-base-en-v1.5`) | Local persistent vector store (`data/chroma/`) with ticker & UTC-timestamp metadata filters |
| **Postgres 16 (`airflow-db`)** | Airflow 3 metadata tables (no host port exposed) | Isolated strictly from application data in TimescaleDB |

---

## Quantitative ML, NLP & RAG Evaluation

Every metric below was cross-verified directly against generated report files in `reports/`. No numbers are extrapolated or fabricated.

### 1. Financial News Sentiment — FinBERT vs VADER

Source: [`reports/sentiment_eval.json`](reports/sentiment_eval.json) (`n = 31` evaluated labeled rows: `6` positive, `24` neutral, `1` negative).

| Model | Correct | Accuracy (95% Wilson CI) | Macro-F1 | Positive F1 | Neutral F1 | Negative F1 |
|---|---:|---|---:|---:|---:|---:|
| **FinBERT (`ProsusAI/finbert`)** | 27 / 31 | **87.1%** [71.1%, 94.9%] | **0.702** | 0.667 | 0.939 | 0.500 |
| VADER | 7 / 31 | 22.6% [11.4%, 39.8%] | 0.349 | 0.303 | 0.077 | 0.667 |

<p align="center">
  <img src="docs/assets/sentiment-confusion-matrix.png" alt="VADER vs FinBERT Confusion Matrices (n=31)" width="85%" />
</p>

<sub><em>With `n = 31` samples, 95% Wilson CIs are wide (~±10–14 pp at `n = 50`). VADER misclassifies 22/24 neutral financial headlines as positive, while FinBERT identifies 23/24 accurately.</em></sub>

### 2. Next-Day Stock Forecasting — Walk-Forward XGBoost vs PriceLSTM

Source: [`reports/forecasting/comparison.md`](reports/forecasting/comparison.md) (aligned common rows across all models; `WF_GAP_DAYS=1`, rolling `1,000`-day train window, 15 causal OHLCV/market features).

**Test Window (`2022–2024`, aligned `N = 35,453` across 739 trading days)**

| Model | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2022 | 2023 | 2024 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Always-Up | 51.46% [49.92%, 53.06%] | 51.46% | 100.00% | — | — | 51.33% | 52.56% | 50.49% |
| Persistence | 49.28% [48.33%, 50.18%] | 50.72% | 50.75% | 21.17 | 44.16 | 49.39% | 49.65% | 48.81% |
| **XGBoost** | **51.67%** [50.18%, 53.11%] | 52.27% | 70.16% | 21.23 | 44.17 | 52.30% | 52.26% | 50.46% |
| PriceLSTM (`seq=30`) | 50.30% [49.23%, 51.35%] | 51.66% | 53.26% | 22.65 | 47.10 | 51.70% | 49.59% | 49.61% |

**Holdout Window (`2025–latest`, aligned `N = 22,536` across 473 trading days)**

| Model | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2025 | 2026 |
|---|---|---:|---:|---:|---:|---:|---:|
| Always-Up | 49.20% [47.19%, 51.35%] | 49.20% | 100.00% | — | — | 49.97% | 48.34% |
| Persistence | 48.77% [47.55%, 49.95%] | 47.96% | 48.48% | 27.73 | 58.53 | 49.95% | 47.46% |
| XGBoost | 49.23% [47.26%, 51.30%] | 49.13% | 90.51% | 27.74 | 58.42 | 50.32% | 48.02% |
| **PriceLSTM (`seq=30`)** | **49.86%** [48.54%, 51.25%] | 49.34% | 71.39% | 29.10 | 60.71 | 49.81% | 49.92% |

**Top-10 Equal-Weight Daily Rebalanced Simulation (`10 bps/side` transaction cost)**

| Strategy | Test Gross Ann Ret | Test Net Ann Ret | Test Net Sharpe | Test Max DD | Test Turnover | Holdout Gross Ann Ret | Holdout Net Ann Ret | Holdout Net Sharpe | Holdout Max DD | Holdout Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGB Top-10 | 19.20% | -15.12% | -1.34 | -43.38% | 134.72% | 9.21% | -16.73% | -1.40 | -36.91% | 107.57% |
| LSTM Top-10 | 21.62% | 4.63% | -0.08 | -20.96% | 59.70% | 13.69% | -1.50% | -0.46 | -19.57% | 56.96% |
| **EW-50 Buy & Hold** | 15.77% | **15.70%** | **0.62** | **-15.05%** | 0.24% | 8.26% | **7.72%** | **0.10** | **-12.61%** | 1.97% |
| NIFTY 50 Buy & Hold | 10.69% | 10.66% | 0.29 | -16.47% | 0.14% | 5.20% | 5.15% | -0.08 | -14.82% | 0.21% |

| Cumulative Equity Curves (Net of 10 bps/side) | Directional Accuracy by Calendar Year |
|---|---|
| <img src="docs/assets/equity-curves.png" alt="Net Equity Curves Test vs Holdout" /> | <img src="docs/assets/forecasting-accuracy-by-year.png" alt="Directional Accuracy by Year" /> |

> **Honest takeaway:** Neither XGBoost nor PriceLSTM delivers a statistically reliable next-day directional edge on the untouched 2025–2026 holdout (both 95% CIs span `50%`). Daily turnover (`57–135%`) creates `15–34%/yr` cost drag at `10 bps/side`, erasing gross returns and motivating longer holding horizons (5–20d) rather than 1-day rebalancing.

### 3. 5-Day Calibrated Signal Classifier, Risk Scorer & SHAP Explainability

Sources: [`reports/signals/baseline_val.md`](reports/signals/baseline_val.md), [`reports/signals/tuning.md`](reports/signals/tuning.md), [`reports/signals/signal_summary.md`](reports/signals/signal_summary.md), [`reports/signals/risk_snapshot.md`](reports/signals/risk_snapshot.md), [`reports/signals/ohlcv_scan.md`](reports/signals/ohlcv_scan.md).

- **Setup:** 3-class LightGBM (`SELL` `< -2%`, `HOLD` `[-2%, +2%]`, `BUY` `> +2%` over `SIGNAL_HORIZON_DAYS=5`), 30 strictly causal features (trend, oscillators, volatility/drawdown, market/sector relative returns, calendar, lagged `d+1` FII/DII flows, news sentiment; P/E & fundamentals intentionally excluded because the table is not point-in-time).
- **Data integrity audit:** Full-history scan over `117,477` OHLCV rows across 49 symbols found and removed `4` `TECHM` reversal glitches (`+100%` / `-50%` single-day spikes). Removing them corrected `TECHM`’s composite risk score from `82.73` (`High`) to `40.96` (`Medium`).
- **Purged Optuna tuning (`<= 2021-12-31`, `N = 46,280`, 40 trials, 3 folds, embargo `5d`):** Best trial `#38` reached mean Macro-F1 `0.3719` (`fold_std = 0.0255`) vs S4 defaults `0.3620` (`fold_std = 0.0159`)—a `+0.0099` delta that does **not** exceed fold-to-fold noise.
- **2022 Baseline Validation (`N = 11,523`):** Balanced LightGBM Macro-F1 `0.3516` vs unweighted `0.3466`, class-prior random `0.3366`, trend rule `0.2984`, Always-HOLD `0.1992`.
- **OOS Calibrated Evaluation (`prior_temp` = undo balanced class weights → scalar temperature → `argmax(p_cal / priors)`):**

| Year | Rows | SELL% | BUY% | Collapse (`>=3%`) | Macro-F1 | Always-HOLD F1 | ECE Before → After | Rank-IC (95% CI) | Q5–Q1 Spread (95% CI) | BUY–SELL Spread (95% CI) |
|---|---:|---:|---:|---|---:|---:|---|---|---|---|
| 2023 | 11,760 | 38.4% | 48.2% | PASS | 0.2894 | 0.2347 | 0.0420 → 0.0871 | -0.0104 [-0.0292, +0.0091] | +0.001% [-0.250%, +0.245%] | -0.052% [-1.736%, +1.491%] |
| 2024 | 11,808 | 0.0% | 76.5% | FAIL | 0.2528 | 0.2138 | 0.1131 → 0.0996 | +0.0104 [-0.0173, +0.0368] | +0.184% [-0.049%, +0.420%] | n/a (0d) |
| 2025 | 11,952 | 16.6% | 35.0% | PASS | 0.4082 | 0.2344 | 0.1062 → 0.0787 | **+0.0494** [+0.0258, +0.0741] | **+0.329%** [+0.110%, +0.557%] | +0.052% [-0.370%, +0.467%] |
| 2026 YTD | 10,715 | 1.8% | 18.5% | FAIL | 0.3034 | 0.2129 | 0.0417 → 0.0538 | +0.0158 [-0.0081, +0.0394] | **+0.239%** [+0.011%, +0.463%] | +0.216% [-0.951%, +1.483%] |

- **Composite Risk Snapshot (`as_of = 2026-12-09`, 49 scored, 0 Unknown):** Weights `vol 0.30 / beta 0.25 / mdd 0.25 / neg_sent 0.20` (renormalized over available components; fail-closed `Unknown` if `< 252d` history or `|daily ret| > 20%` suspect window). Distribution: `High = 8`, `Medium = 35`, `Low = 6`. Highest: `TMPV (84.28)`, `ADANIENT (79.57)`; Lowest: `SUNPHARMA (19.58)`, `CIPLA (22.21)`.

| Global Mean `\|SHAP\|` Across Classes | Per-Stock SHAP Waterfall (`RELIANCE`, `2023-12-21`) |
|---|---|
| <img src="docs/assets/shap-global.png" alt="Global LightGBM SHAP Feature Importance" /> | <img src="docs/assets/shap-waterfall-reliance.png" alt="RELIANCE SHAP Waterfall" /> |

<sub><em>Transparency note: SHAP surfaced that during the 2023–2025 FII/DII data gap (`842` missing trading days) trees leaned on NaN/calendar regime proxies (`dii_net_5d`, `fii_net_5d`, `month`). Explanations filter calendar/NaN features from top-3 drivers and append a footnote disclosing their share whenever `>= 25%` of `|SHAP|`.</em></sub>

### 4. NIFTY 50 Pre-Market Next-Day Direction (`2019–2026`)

Source: [`reports/nifty/nifty_eval.md`](reports/nifty/nifty_eval.md) (17 strictly point-in-time features predicted at `08:30 IST`: Indian data `<= T-1`; US/FX/commodities with calendar date `< T`).

| Model | N | Accuracy | Bal Acc | ROC-AUC | Brier | Log-Loss | Edge vs Always-Up (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| **XGBoost (calibrated)** | 1,957 | **0.5856** | **0.5735** | 0.5979 | 0.2440 | 0.6824 | **+4.70%** [+2.09%, +7.15%] |
| XGBoost (raw) | 1,957 | 0.5789 | 0.5607 | 0.6029 | 0.2408 | 0.6746 | +4.04% [+1.84%, +6.34%] |
| Logistic Regression (scaled) | 1,957 | 0.5841 | 0.5727 | **0.6041** | **0.2407** | 0.6760 | +4.55% [+1.89%, +7.36%] |
| Previous-Day Direction | 1,957 | 0.5462 | 0.5435 | 0.5435 | 0.2479 | 0.6889 | +0.77% [-2.10%, +3.83%] |
| Always-Up | 1,957 | 0.5386 | 0.5000 | 0.4832 | 0.2487 | 0.6906 | +0.00% |

- **Sigmoid calibration ECE:** `0.0437`. **Top-3 global SHAP drivers:** `spx_ret_1d` (`0.26810`), `fii_z_5d` (`0.07626`), `dii_z_5d` (`0.02811`).
- **Regime caveat:** Accuracy varies sharply across years (`+14.92%` edge in `2022` vs `+0.80%` CI `[-4.42%, +6.43%]` in `2025` and `+3.91%` CI `[-6.52%, +14.36%]` in `2026`), and matches scaled Logistic Regression (`58.41%`) closely—indicating a mostly linear overnight S&P 500 + flow lead effect.

### 5. RAG Retrieval Benchmark

Source: [`reports/rag/retrieval_benchmark.md`](reports/rag/retrieval_benchmark.md) (`BAAI/bge-base-en-v1.5`, Chroma cosine, `42` articles, `30` queries, `10` empty rows skipped).

| Config | Chunks | Recall@1 | Recall@5 | Recall@10 | MRR | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| `128 / 16` · `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 78.7 ms |
| `512 / 50` · `headline+summary` *(selected)* | 42 | **0.533** | 0.700 | 0.783 | **0.638** | 84.0 ms |

<sub><em>Note: Short RSS texts (`<= 191` tokens; 76.2% empty summaries in the audited snapshot) cause `128`, `256`, and `512` token chunk sizes to produce identical 1-chunk-per-article indexes. Differences `< 0.08` are within sampling noise at 30 queries.</em></sub>

### Known Data & Modeling Limitations

- **Survivorship bias:** Backtests use a static NIFTY 50 list (subsequently synced on `2026-12-22` against NSE’s official `ind_nifty50list.csv`; `TATAMOTORS → TMPV` demerger starts `2025-10-14`).
- **Historical coverage gaps:** Step 2.3 training had an `842`-trading-day FII/DII gap (`2023-07-17` to `2026-10-08`) and `0` historical `daily_sentiment` rows (automated daily fetching and scoring now run in Airflow DAGs).
- **Non-point-in-time fundamentals:** `fundamentals` stores only the latest overwritten snapshot, so P/E, P/B, ROE, and D/E are excluded from ML training and tagged `point_in_time=False` inside LLM prompts.
- **Delayed/indicative market data:** `stream-prices` polls `yfinance` every `15 s` rather than consuming an exchange Level-1 feed.

---

## Automated Pipelines (Airflow 3.2.2)

| DAG | Schedule (`Asia/Kolkata`) | Task Graph & Fault Isolation |
|---|---|---|
| **`nse_daily_pipeline`** | `15 16 * * 1-5` (16:15 IST EOD) | `check_trading_day` (short-circuits holidays/weekends) → parallel `[fetch_ohlcv, fetch_fundamentals (Fri), fetch_news, fetch_fii_dii*, load_macro_eod*]` → `compute_indicators` → `store` (core OHLCV+indicators decoupled from `store_fundamentals`/`store_news`) → `update_redis` → `refresh_index` → `score_news*` → `aggregate_sentiment*` → `index_news` / `generate_signals` / `predict_prices` → `analyze_all*` |
| **`nifty_premarket`** | `30 8 * * 1-5` (08:30 IST Pre-Market) | `check_trading_day` → parallel `[load_macro, refresh_index, fetch_fii_dii*]` → `predict_nifty` → `nifty_narrative*` |

<sub><em>`*` Non-fatal isolated branches emit warning notifications via `src/alerts/notifier.py` without failing core data ingestion. Every task takes explicit `ds` (never `datetime.now()`) and uses idempotent UPSERTs/unique indexes. Operational procedures: [`docs/PIPELINE_RUNBOOK.md`](docs/PIPELINE_RUNBOOK.md).</em></sub>

---

## Security, Auth & Real-Time Streaming

- **Password & JWT hygiene:** `bcrypt` (`BCRYPT_ROUNDS=12`, rejects `>72` UTF-8 bytes rather than silently truncating); HS256 JWTs require `JWT_SECRET >= 32` chars; dummy bcrypt verification equalizes timing on missing users.
- **Atomic revocation & rotation:** Access tokens (`15 min`) checked against Redis blacklist `bl:{jti}` (fails closed); refresh tokens (`7 d`) rotated atomically via Redis `GETDEL refresh:{jti}` so replay attempts immediately return `401`.
- **Strict BFF boundary:** Next.js `src/proxy.ts` skips prefetch requests to prevent concurrent refresh races, refreshes tokens once silently, and forwards updated cookies to Server Components. All `POST`/`PUT`/`PATCH`/`DELETE` BFF auth routes enforce `assertSameOrigin()`.
- **WebSocket security & fan-out:** Browser calls `POST /api/auth/ws-ticket` for a single-use `30 s` ticket (`wsticket:{t}` consumed via `GETDEL`). `Origin` validated against `WS_ALLOWED_ORIGINS` before `accept()`. `PriceHub` runs one shared async `psubscribe prices:*` listener (`WS_MAX_CONNECTIONS=200`, `10` symbols/client, `30 s` ping / `60 s` idle timeout).
- **Per-IP rate limits & quotas:** FastAPI identifies callers strictly by direct peer IP (`X-Client-IP` / `X-Forwarded-For` ignored). Limits: `100/min` general, `10/min` `/auth/login`, `5/min` `/auth/register`, `50/day` IST signal quota (`free` tier; unlimited `premium`), `5/hr` on-demand LLM analysis (`premium`), `3/hr` test Web Push.
- **Push-only Service Worker:** `frontend/public/sw.js` contains zero `fetch` listeners and zero `caches.*` calls (enforced by unit test `sw-guard.test.ts`). Logout attempts push unsubscribe before clearing session cookies so shared browsers never leak alerts across accounts.

---

## API Surface & CLI

### FastAPI Endpoints (`32` REST routes under `/api/v1` + `1` WebSocket route)

| Group | Endpoints | Auth / Tier |
|---|---|---|
| **System** | `GET /health` | Public (rate-limit exempt) |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `POST /auth/ws-ticket` | Public / `require_user` |
| **Market & Stocks** | `GET /market/overview`, `GET /stocks`, `GET /stocks/{symbol}`, `GET /stocks/{symbol}/ohlcv`, `GET /stocks/{symbol}/similar`, `GET /stocks/{symbol}/news` | Public (`100/min`/IP) |
| **Signals** | `GET /stocks/{symbol}/signal` | `require_user_metered` (`50/d` free, ∞ premium) |
| **Screener** | `GET /screener`, `GET /screener/universe` | Public (`min_confidence` requires `premium`) |
| **NIFTY** | `GET /nifty/prediction`, `GET /nifty/macro` | Public (Redis cached `300s`) |
| **Watchlist** | `GET /watchlist`, `GET /watchlist/quotes`, `PUT /watchlist/{symbol}`, `DELETE /watchlist/{symbol}` | `require_user` (max `50` items) |
| **Alerts & Push** | `GET/POST /alerts`, `PATCH/DELETE /alerts/{id}`, `GET /push/public-key`, `POST/DELETE /push/subscribe`, `POST /push/test` | `require_user` (`3` free / `25` premium alerts; `5` subs/user) |
| **AI Analysis** | `POST /analysis/generate`, `GET /analysis/status/{task_id}` | `require_premium` (`5/hr`/user) |
| **Streaming** | `WS /ws/prices?ticket=<t>` *(or `?token=<jwt>`)* `[&symbols=A,B]` | Origin check + ticket (`GETDEL`) / JWT |

### CLI Subcommands (`python main.py <command>` — `21` commands)

| Stage | Commands |
|---|---|
| **Data & Health** | `load-db`, `init-db`, `load-fundamentals`, `load-fii-dii`, `load-macro`, `data-status`, `run-pipeline`, `start-scheduler` |
| **NLP & RAG** | `score-news`, `compute-sentiment`, `index-news`, `analyze`, `analyze-all` |
| **ML & Forecasting** | `predict-prices`, `generate-signals`, `predict-nifty`, `nifty-narrative` |
| **Users, Live & Alerts** | `set-tier`, `gen-vapid`, `stream-prices`, `check-alerts` |

---

## Verification & Performance

### Test Suites (re-run live for this README)

```bash
# Backend (pytest, 70 test files; slow model-loading tests excluded by pytest.ini)
.venv/bin/pytest -q -m "not slow"
# → 554 passed, 30 skipped, 1 deselected, 6 warnings

# Frontend (Vitest, 23 test files)
cd frontend && npm test
# → Test Files 23 passed (23) | Tests 145 passed (145)
```

### Mobile Lighthouse Scores (from Step 4.3 S17 verification in [`docs/STEP_4_3_WATCHLIST_ALERTS.md`](docs/STEP_4_3_WATCHLIST_ALERTS.md))

| Route | Perf | A11y | BP | SEO | LCP | TBT | CLS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `/` | `99` | `100` | `100` | `100` | `1.0 s` | `120 ms` | `0.006` |
| `/stocks/RELIANCE` | `94` | `100` | `100` | `100` | `1.1 s` | `290 ms` | `0` |
| `/screener` | `98` | `100` | `100` | `100` | `1.0 s` | `170 ms` | `0.002` |
| `/nifty` | `96` | `100` | `100` | `100` | `1.1 s` | `220 ms` | `0` |
| `/watchlist` | `100` | `100` | `100` | `63`* | `0.8 s` | `60 ms` | `0` |
| `/settings` | `100` | `100` | `100` | `63`* | `0.8 s` | `30 ms` | `0` |

<sub><em>*`/watchlist` and `/settings` intentionally disallow crawlers in `frontend/src/app/robots.ts`.</em></sub>

### WebSocket Load Test Baseline (from Step 3.2 S7 log in [`docs/STEP_3_2_AUTH_STREAMING.md`](docs/STEP_3_2_AUTH_STREAMING.md))

- Harness: [`loadtest/locustfile.py`](loadtest/locustfile.py) (`locust`, `websocket-client`).
- Baseline (`100` concurrent users, `10/s` spawn, `2m`, `WS_MAX_CONNECTIONS=200`): **`0 / 2,245` failures (`0.00%`)**, `ws:connect` `100/100` (p50 `22 ms`, p95 `31 ms`, max `195 ms`), `GET /stocks` `550/550` (p50 `340 ms`, p95 `460 ms`), `1,395` live ticks delivered. *(Ran on a Saturday, so `yfinance` emitted Friday’s final `1m` bar timestamp; all `1,395` ticks spanned `105 s` matching the test window.)*

---

## Project Structure

```text
StockX/
├── config/                  # Single source of truth: settings.py, nse_holidays.py
├── dags/                    # Airflow 3.2 DAGs: nse_daily_pipeline.py, nifty_premarket.py
├── docker/                  # airflow/Dockerfile (Airflow 3.2 + CPU-only PyTorch)
├── docker-compose.yml       # Local stack (TimescaleDB, MongoDB, Redis, Airflow 3.2)
├── migrations/              # 14 Alembic revisions (0001_core_schema .. 0014_alert_attempts)
├── src/
│   ├── data_ingestion/      # yfinance OHLCV/fundamentals/macro, RSS news, FII/DII, glitch repair
│   ├── database/            # DataStore facade over TimescaleDB, MongoDB, and Redis
│   ├── analytics/           # Technical indicators (SMA, EMA, RSI, MACD, Bollinger)
│   ├── quality/             # Pre-load validators & full-history OHLCV integrity scanner
│   ├── pipeline/            # Airflow task functions & legacy CLI runner
│   ├── nlp/                 # VADER + FinBERT scoring, recency-weighted daily aggregation, eval
│   ├── forecasting/         # Step 2.2 walk-forward XGBoost & PriceLSTM + prediction registry
│   ├── signals/             # Step 2.3 LightGBM, Optuna tuning, prior_temp calibration, risk, SHAP
│   ├── rag/                 # Chunking, bge-base embeddings, ChromaDB vector store, benchmark, context
│   ├── llm/                 # Gemini client, Pydantic schemas, numeric grounding validator, chains
│   ├── nifty/               # Step 2.4 point-in-time NIFTY 50 macro features & ensemble model
│   ├── auth/                # bcrypt password hashing & HS256 JWT + Redis rotation/blacklist
│   ├── streaming/           # yfinance live price publisher (15s) & async Redis PriceHub
│   ├── alerts/              # Notifier, price alert evaluator, Web Push sender & worker loop
│   ├── api/                 # FastAPI app, rate limiter, services & 10 routers
│   ├── sync/                # Read-only data-status freshness & gap auditor
│   └── utils/               # Structured logger & NSE trading calendar helpers
├── frontend/                # Next.js 16 (React 19, Turbopack, Tailwind, Motion, TanStack, Zustand)
│   ├── public/sw.js         # Push-only service worker (no fetch interception / no caches)
│   └── src/                 # App Router pages, BFF /api/* routes, proxy.ts, components, libs, 23 test files
├── loadtest/                # Locust WebSocket + REST load test harness
├── scripts/                 # stack_health.sh, api_smoke.sh
├── tests/                   # 70 pytest modules (unit, API, DAG, security, offline ML/RAG/LLM)
├── reports/                 # Cross-verified markdown/JSON evaluation reports
└── docs/                    # Architecture/phase docs, runbook, screenshots/, and ML chart assets/
```

---

## Quick Start (Local Only)

**Prerequisites:** Docker & Compose v2, Python 3.11+, Node.js `>= 20.9`.

```bash
# 1. Configure environment & set a strong JWT_SECRET (>= 32 chars)
cp .env.example .env
python3 -c "import secrets; print('JWT_SECRET=' + secrets.token_hex(32))"

# 2. Start backing stores (TimescaleDB :5433, MongoDB :27018, Redis :6379) & Airflow (:8080)
docker compose up -d

# 3. Install Python dependencies (CPU-only PyTorch first to avoid CUDA wheels)
python3.11 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-ml.txt -r requirements-api.txt

# 4. Run migrations & generate VAPID keys (optional, for Web Push alerts)
alembic upgrade head
python main.py gen-vapid

# 5. Start API, live price publisher, and alert worker (separate terminals)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
python main.py stream-prices --interval 15 --always   # drop --always during 09:15–15:30 IST
python main.py check-alerts --interval 60 --always

# 6. Start the Next.js 16 frontend
cd frontend
cp .env.local.example .env.local
npm ci && npm run dev                                  # http://localhost:3000
```

> Upgrade a user to `premium` tier anytime (takes effect immediately; tier is read live from PostgreSQL):
> ```bash
> python main.py set-tier --email you@example.com --tier premium
> ```

- Verify local stack health: `bash scripts/stack_health.sh` and `bash scripts/api_smoke.sh`.
- Audit data freshness across all stores: `python main.py data-status`.

---

## Documentation Index

| Document | Scope |
|---|---|
| [`docs/PIPELINE_RUNBOOK.md`](docs/PIPELINE_RUNBOOK.md) | Stack ops, Airflow 3 task clearing, logs & backfills |
| [`docs/STEP_2_2_FORECASTING.md`](docs/STEP_2_2_FORECASTING.md) | Walk-forward XGBoost & PriceLSTM methodology & results |
| [`docs/STEP_2_3_SIGNALS.md`](docs/STEP_2_3_SIGNALS.md) | 5-day signal classifier, Optuna tuning, calibration, risk & SHAP |
| [`docs/STEP_2_4_RAG.md`](docs/STEP_2_4_RAG.md) | ChromaDB RAG benchmark, grounded LLM narratives & NIFTY forecast |
| [`docs/STEP_3_2_AUTH_STREAMING.md`](docs/STEP_3_2_AUTH_STREAMING.md) | JWT/Redis auth flow, endpoint gating, WS contract & Locust baseline |
| [`docs/STEP_4_1_FRONTEND.md`](docs/STEP_4_1_FRONTEND.md) | Next.js 16 shell, httpOnly BFF auth, Markets & live WS indices |
| [`docs/STEP_4_2_FRONTEND.md`](docs/STEP_4_2_FRONTEND.md) | Stock detail charts, Screener, NIFTY macro & treemap |
| [`docs/STEP_4_3_WATCHLIST_ALERTS.md`](docs/STEP_4_3_WATCHLIST_ALERTS.md) | Watchlist, one-shot price alerts, Web Push SW & S17 Lighthouse |
