# StockX — Project Context (read this first)

## Project
NSE/BSE AI Stock Analysis Platform. Phase 1 (multi-DB storage + Airflow pipeline) and Phase 2 Steps 2.1–2.2 are DONE; now in Phase 2, Step 2.3 (Signals & risk).

## Rules for any AI working here
- Read this file first. Open ONLY files named in the task.
- `config/settings.py` is the single source of truth — all constants, URLs, credentials live there (secrets come from `.env` via python-dotenv; real env vars override `.env`).
- Use `src/utils/logger.py` for all logging. `print()` is allowed ONLY inside `if __name__ == "__main__":` demo blocks.
- Follow the style already in each file (same comment headers, same import order).
- Edit existing files minimally (never rewrite wholesale) and list exactly what changed.
- Create only the files named in the task. No extra docs or plan files (the only docs/scripts allowed are the ones a task names).
- Keep explanations to a short "What to understand" note (max 8 lines).
- Every session ends with: exact commands for me to run + 2 "break it" experiments with the expected failure.
- If a session prompt's column/field names differ from "Data contracts" below, THIS FILE WINS.

## Stack
| Store / Service | Image | Purpose |
|---|---|---|
| PostgreSQL + TimescaleDB | timescale/timescaledb:latest-pg16 | OHLCV hypertable, fundamentals, technical_indicators, daily_sentiment |
| MongoDB | mongo:7 | news_articles (unstructured) |
| Redis | redis:7-alpine | Cache only — never primary storage |
| airflow-db | postgres:16 | Airflow metadata only; NO host port; never mixed with Timescale |
| Airflow | pinned apache/airflow 3.x | LocalExecutor (no Celery); api-server on host port 8080; scheduler + dag-processor |

SQLAlchemy (connection pool) is the Python interface to TimescaleDB. Alembic handles all schema migrations.

## Networking: host vs container
- Host ports: TimescaleDB = `localhost:5433`, MongoDB = `localhost:27018`, Redis = `localhost:6379`, Airflow UI = `localhost:8080`.
- Inside Docker (Airflow containers): use SERVICE NAMES and INTERNAL ports (Timescale `5432`, Mongo `27017`, Redis `6379`; confirm service names in `docker-compose.yml`). Never `5433`/`27018`. `airflow-db` has NO host port.
- Same code, different env vars only — no code changes between host and container.

## Schema / Data contracts
- **ohlcv**: `(symbol TEXT, timestamp TIMESTAMPTZ, open, high, low, close, volume, vwap NUMERIC)` — PK `(symbol, timestamp)`, hypertable on `timestamp`. Daily bars; validators compare bar date (IST) with `ds`.
- **fundamentals**: `(symbol TEXT PK, pe_ratio, pb_ratio, market_cap, roe, debt_equity NUMERIC, updated_at TIMESTAMPTZ)`.
- **technical_indicators**: `(symbol TEXT, timestamp TIMESTAMPTZ, sma_20, sma_50, sma_200, rsi_14, macd, macd_signal, macd_hist, bb_upper, bb_middle, bb_lower NUMERIC)` — PK `(symbol, timestamp)`.
- **MongoDB news_articles**: unique index on `url`; fields: `ticker[]`, `headline`, `summary`, `published_ist`, `source`, `url`, `sentiment` (null until Step 2.1).
- **Redis keys**: `price:{SYMBOL}` TTL=60s, `index:NIFTY50` TTL=30s (live); daily EOD DAG uses `settings.REDIS_EOD_TTL` (default 18h).

## Pipeline design rules
- Every pipeline function takes `ds: str` ("YYYY-MM-DD"). Never `datetime.now()` / `today()`. In Airflow, `ds` comes only from context.
- Idempotent: rerunning the same `ds` gives the same result with no duplicates (UPSERT on PKs, unique `url` in Mongo, staging files overwritten).
- Tasks hand off FILE PATHS (`data/staging/{ds}/ohlcv.parquet`, `fundamentals.parquet`, `news.json`, `indicators.parquet`), never DataFrames.
- Validators return `ValidationResult` and never raise; `raise_if_failed()` raises `DataQualityError`. Validate BEFORE storing.
- `notify()` (Telegram/email/console) must NEVER raise.
- Indicators: no look-ahead bias; ~60 trading days of history before `ds` only. NSE holidays live in `config/nse_holidays.py`.

## Phase 1 - DONE
- **DB & Storage**: `src/database/postgres.py` (SQLAlchemy + QueuePool), `src/storage/timescale.py` (`TimescaleStore`), `src/database/data_store.py` (`DataStore` facade over Timescale, Mongo, Redis), Alembic migrations (`0001_core_schema.py`, `0002_continuous_aggregates.py`), `sql/mastery_query.sql`.
- **Ingestion & Analytics**: `src/data_ingestion/` (`stock_fetcher`, `news_scraper`, `ticker_matcher`, `load_to_db`, `fetch_fundamentals`), `src/analytics/indicators.py` (`sma_20/50`, `rsi_14`, `macd`, `bollinger`).
- **Pipeline, Quality & Alerts**: `src/quality/validators.py`, `src/alerts/notifier.py`, `src/pipeline/` (`extract.py`, `load.py`, plus legacy `pipeline_runner.py` and `scheduler.py` kept until explicitly removed), `config/nse_holidays.py`.
- **Airflow & Ops**: `dags/nse_daily_pipeline.py` (DAG id `nse_daily_pipeline`, schedule `15 16 * * 1-5` Asia/Kolkata, `catchup=False`, `max_active_runs=1`, `retries=2`; `check_trading_day -> fetch_* -> compute_indicators -> store -> update_redis`, `on_failure_callback` alerts), `docker-compose.yml`, `docker/airflow/Dockerfile`, `scripts/stack_health.sh`, `docs/PIPELINE_RUNBOOK.md`.
- **Staging layout**: `data/staging/{ds}/{ohlcv.parquet,fundamentals.parquet,news.json,indicators.parquet}`.

## Phase 2 rules
- ML deps only in requirements-ml.txt. Model-loading tests are @pytest.mark.slow. Models cache to settings.HF_CACHE_DIR.
- No look-ahead: a feature for day ds may only use information available at ds 15:30 IST.

## Step 2.1 — NLP & sentiment (DONE)
- Mongo `news_articles.sentiment`: `{vader: {compound, pos, neu, neg, scored_at}, finbert: {label, p_positive, p_neutral, p_negative, score, model, scored_at}}`; `score = p_positive - p_negative`; normalise `null` to `{}` before `$set` on `sentiment.vader`.
- TimescaleDB `daily_sentiment`: `(symbol TEXT, trade_date DATE, finbert_score NUMERIC, vader_score NUMERIC, n_articles INT, computed_at TIMESTAMPTZ)` PK `(symbol, trade_date)`; no row when no articles (never fabricate 0).
- Recency weight = `0.5 ** (age_hours / SENTIMENT_HALF_LIFE_HOURS)` from `as_of = ds` 15:30 IST within `SENTIMENT_LOOKBACK_HOURS`; `news.ticker` array contributes to every listed ticker.
- Checklist [x]: S0 setup+refresh, S1 VADER, S2 FinBERT, S3 `python main.py score-news`, S4 50-example eval, S5 `daily_sentiment` migration+aggregation, S6 sentiment vs price plot.

## Step 2.2 — Time-series modelling (DONE)
- Data contracts: bare DB symbols (`RELIANCE`, not `.NS`); `trade_date = timestamp.tz_convert("Asia/Kolkata").date`; `close` = split-adjusted `Close`; reversal glitches (>=30% spike undone next day) are data errors.
- Universe: 50 NIFTY 50 configured, 49 with OHLCV (`TATAMOTORS`->`TMPV` starting `2025-10-14`, NaN until ~200d & risk `Unknown` until 252d; `LTIM` 0 rows / 404 on yfinance).
- Rules: indicators via `src/analytics/indicators.py` (not `technical_indicators` table); `shift(-1)` only in `make_targets`; chronological splits with `WF_GAP_DAYS` embargo; per-stock scaling on train only; seeds from `config/settings.py`; code in `src/forecasting/`, outputs in `reports/forecasting/`. No stretch goals.
- TimescaleDB `price_predictions`: `(symbol TEXT, trade_date DATE, model_name TEXT, horizon_days INT, prob_up NUMERIC, pred_return NUMERIC, model_version TEXT, created_at TIMESTAMPTZ)` PK `(symbol, trade_date, model_name, horizon_days)` (as-of `trade_date` -> next trading day).
- Interfaces: `src/forecasting/sentiment_features.py` (`load_daily_sentiment`, `build_sentiment_features` -> `finbert_score`, `n_articles`, `has_news`, `sent_3d_mean`), `DataStore.upsert_predictions` / `get_latest_predictions`, `DataStore.upsert_daily_sentiment` / `get_daily_sentiment`.
- Checklist [x]: S0 setup+audit, S1 10y OHLCV+NIFTY backfill, S2 EDA+baselines, S3 features+targets, S4 walk-forward splits, S5 XGBoost, S6 LSTM dataset+scaler, S7 PriceLSTM, S8 sentiment+XGBoost, S9 aligned comparison+Top-10 sim, S10 `price_predictions` migration, registry & daily inference.

## Step 2.3 — Signals & risk
- Rules: `shift(-h)` for labels ONLY in `src/signals/labels.py`; embargo `>= SIGNAL_HORIZON_DAYS` between any train end and test start (5-day labels overlap); no P/E or other fundamentals as training features (no point-in-time history); missing sentiment/flows stay NaN, never 0; flows for day `d` are usable only from `d+1` (published after close); hyperparameters tuned only on data `<= SIGNAL_TUNE_END`, `SIGNAL_TEST_YEAR` evaluated after params are frozen; every signal ships with confidence + risk rating + `SEBI_DISCLAIMER`; code in `src/signals/`, outputs in `reports/signals/`; no stretch goals (no SMOTE, no ensembles, no Airflow wiring — Airflow image has no ML deps).
- TimescaleDB `fii_dii_flows`: `(trade_date DATE PK, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net NUMERIC, source TEXT, loaded_at TIMESTAMPTZ)` (Rs crore, cash market; usable from `trade_date + 1`); interfaces: `DataStore.upsert_fii_dii` / `get_fii_dii`, `python main.py load-fii-dii [--file PATH]`.
- `SIGNAL_FEATURE_COLUMNS` (30, `src/signals/features_signal.py`): Trend (`ma5, ma20, ma50, ma200, ma20_vs_ma50, ma50_vs_ma200, dist_52w_high, ret_5d, ret_20d`), Oscillators (`rsi_14, macd, macd_hist, bb_position`), Vol/volume (`vol_20d, vol_60d, vol_change_20d, mdd_60d`), Market/sector (`nifty_ret_5d, nifty_ret_20d, sector_ret_5d, sector_ret_20d, rel_nifty_20d, rel_sector_20d, beta_60d`), Calendar (`day_of_week, month`), Flows (`fii_net_5d, dii_net_5d`), Sentiment (`sent_3d_mean, n_articles_3d`).
- Checklist: [x] S0 setup+audit [x] S1 FII/DII loader [x] S2 30-feature vector [x] S3 labels & purged splits [x] S4 LightGBM baseline + imbalance [ ] S5 Optuna tuning [ ] S6 calibration + OOS evaluation [ ] S7 risk scorer [ ] S8 SHAP explanations [ ] S9 trading_signals table + daily command [ ] S10 docs & final check
