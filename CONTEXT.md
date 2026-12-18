# StockX — Project Context (read this first)

## Project
NSE/BSE AI Stock Analysis Platform. Phase 1 (multi-DB storage + Airflow pipeline) and Phase 2 (Steps 2.1–2.4) are DONE.
**Next: Phase 3 / Step 3.1 FastAPI** (serves pre-computed `trading_signals`, `stock_analysis`, and `nifty_predictions` via `DataStore` getters).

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
- **stock_analysis**: `(symbol TEXT, trade_date DATE, prompt_version TEXT, model TEXT, status TEXT CHECK ('ok'|'failed'|'skipped'), stance TEXT, confidence_pct NUMERIC, macro_context TEXT, company_developments TEXT, risk_adjusted_view TEXT, key_risks JSONB, cited_articles JSONB, disclaimer TEXT, input_hash TEXT, tokens_in INT, tokens_out INT, errors JSONB, created_at TIMESTAMPTZ)` — PK `(symbol, trade_date, prompt_version)`.
- **macro_daily**: `(series TEXT, trade_date DATE, close NUMERIC, loaded_at TIMESTAMPTZ)` — PK `(series, trade_date)`. Series: `SPX` (`^GSPC`), `INDIAVIX` (`^INDIAVIX`), `USDINR` (`INR=X`), `BRENT` (`BZ=F`).
- **nifty_predictions**: `(trade_date DATE PK, prob_up NUMERIC, prob_std NUMERIC, direction TEXT CHECK ('UP'|'DOWN'), confidence NUMERIC, drivers JSONB, narrative JSONB NULL, model_version TEXT, created_at TIMESTAMPTZ)` (`trade_date` = day being predicted).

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

## Step 2.3 — Signals & risk (DONE)
- Rules: `shift(-h)` for labels ONLY in `src/signals/labels.py`; embargo `>= SIGNAL_HORIZON_DAYS` between any train end and test start; no P/E or other fundamentals as training features; missing sentiment/flows stay NaN, never 0; flows for day `d` usable only from `d+1`; tuned only `<= SIGNAL_TUNE_END`, evaluated OOS after freezing `best_params.json`; calibration (`SIGNAL_CALIBRATION='prior_temp'`) uses `prior_correct` (undo `class_weight='balanced'`) -> scalar `fit_temperature` (`T in [0.5, 5]`) -> `decide_signal` (`argmax(p_cal / priors)`, `confidence = p_cal[chosen]`, `edge = p_buy - p_sell`); explanations never cite NaN or calendar features (reported via footnote when >= 25% of `|SHAP|`); every signal ships with confidence + risk rating + `SEBI_DISCLAIMER`; code in `src/signals/`, outputs in `reports/signals/`.
- TimescaleDB `fii_dii_flows`: `(trade_date DATE PK, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net NUMERIC, source TEXT, loaded_at TIMESTAMPTZ)` (`trade_date + 1`); `DataStore.upsert_fii_dii` / `get_fii_dii`, `python main.py load-fii-dii [--file PATH]`.
- TimescaleDB `trading_signals`: `(symbol TEXT, trade_date DATE, horizon_days INT, signal TEXT, confidence NUMERIC, p_sell, p_hold, p_buy NUMERIC, risk_score NUMERIC, risk_rating TEXT, drivers JSONB, explanation TEXT, model_version TEXT, created_at TIMESTAMPTZ)` PK `(symbol, trade_date, horizon_days)`; `DataStore.upsert_signals` / `get_latest_signals`, `python main.py generate-signals --ds YYYY-MM-DD [--retrain]`.
- Interfaces: `SIGNAL_FEATURE_COLUMNS` (30, `src/signals/features_signal.py`); `src/signals/model_store.py` (`models/signals/<version>/`); `docs/STEP_2_3_SIGNALS.md`.
- Checklist [x]: S0 setup+audit, S1 FII/DII loader, S2 30-feature vector, S3 labels & purged splits, S4 LightGBM baseline, S5 Optuna tuning, S6 calibration + OOS eval, S7 risk scorer, S8 SHAP explanations, S9 `trading_signals` + daily command, S10 docs & final check.
- Checklist [x]: F1 history scan + flows coverage
- Checklist [x]: F2 repair + risk guard (`TECHM` 4 glitches dropped via `repair_symbol`; `ONGC` 2026 `|beta| < 0.1` verified genuine vs `yfinance`, no repair needed)
- Checklist [x]: F3 decision rule + calibration
- Checklist [x]: F4 clean SHAP explanations
- Checklist [x]: F5 no-torch signals import

## Step 2.4 — RAG + LLM (DONE)
- Rules: retrieval for day `ds` may only use articles with published_ist <= ds 15:30 IST; the LLM never invents numbers (every number in generated text must appear in the supplied context); the LLM never changes the quant signal (stance must echo trading_signals.signal); all LLM JSON is validated (pydantic + numeric grounding + citation check) BEFORE storage; failed validation => status='failed' and nothing is shown downstream; SEBI_DISCLAIMER is appended in code, never generated; tests use FakeLLMClient / EphemeralClient / a fake embedder — NO network and NO API key in tests; secrets only via .env (GEMINI_API_KEY); code in src/rag/, src/llm/, src/nifty/; outputs in reports/rag/ and reports/nifty/; no stretch goals.
- Chroma: data/chroma/ (gitignored), collection `news_chunks`, cosine, ids `sha1(url)[:16]:{chunk_idx}`; metadata: url, source, published_ts (int UTC epoch), published_date (int YYYYMMDD), tickers_str ('|RELIANCE|TCS|'), tk_<SYMBOL>=True flags, finbert_score (float, omitted if unscored), chunk_index, n_chunks.
- TimescaleDB new tables: stock_analysis (0007), macro_daily (0008), nifty_predictions (0009).
- NIFTY timing contract: the prediction for trading day T is made 08:30 IST on T; Indian series use data <= previous trading day; US/commodity series use the latest session with calendar date < T.
- NIFTY features (`NIFTY_FEATURE_COLUMNS`, 17, `src/nifty/features_nifty.py`): `nifty_ret_1d`, `nifty_ret_5d`, `nifty_ret_20d`, `nifty_rsi_14`, `nifty_vol_20d`, `nifty_dist_ma50`, `const_vw_ret_1d`, `breadth_1d`, `breadth_5d`, `fii_z_5d`, `dii_z_5d`, `indiavix_level`, `indiavix_chg_1d`, `usdinr_ret_1d`, `brent_ret_1d`, `spx_ret_1d`, `day_of_week`.
- S4 benchmark: `512/50` + `headline+summary` chosen (`MRR=0.638, R@1=0.533, R@5=0.700, R@10=0.783` on 30 queries; HTML-stripped corpus is <=128 tok/article so chunk sizes tie, and `headline+summary` edges `headline_only` on MRR/R@1 within the `0.08` noise band).
- Checklist: [x] S0 setup+news audit, [x] S1 chunking, [x] S2 embeddings+Chroma, [x] S3 filtered search, [x] S4 retrieval benchmark, [x] S5 context builder, [x] S6 LLM client+schema+validators, [x] S7 analysis chain+cache+stock_analysis, [x] S8 macro data+NIFTY features, [x] S9 NIFTY XGBoost+nifty_predictions, [x] S10 NIFTY narrative, [x] S11 pipeline integration+docs, [x] R1 store-skip fix, [x] R2 index refresh, [x] R3 sentiment + news indexing
- Interfaces: `docs/STEP_2_4_RAG.md`, `DataStore.upsert_analysis` / `get_latest_analysis`, `DataStore.upsert_macro` / `get_macro`, `DataStore.upsert_nifty_prediction` / `get_latest_nifty_prediction`, Airflow DAGs `nse_daily_pipeline` (16:15 IST) & `nifty_premarket` (08:30 IST).

## Step 3.1 — FastAPI Serving Layer (DONE)
- Rules: routes using `DataStore` (sync SQLAlchemy/PyMongo/Redis) stay `def` (threadpool), never `async def`; API must never import `torch` or `chromadb` at import time.
- Data contracts: error response `{"error": str, "code": int}` for `HTTPException`, `RequestValidationError` (422), `StockNotFound` (404 `"Stock <SYMBOL> not found"`), rate limit (429 + `Retry-After`), and unhandled `Exception` (500 generic, logged, no trace); `SymbolStr` (`AfterValidator`) & `get_valid_symbol` normalize `.NS` + uppercase against `NIFTY_50_TICKERS`.
- Endpoints (all under `{API_PREFIX}` = `/api/v1`): `GET /health`, `GET /stocks`, `GET /stocks/{symbol}`, `GET /stocks/{symbol}/ohlcv`, `GET /stocks/{symbol}/signal`, `GET /stocks/{symbol}/news`, `GET /nifty/prediction`, `GET /screener`, `POST /analysis/generate`, `GET /analysis/status/{task_id}`.
- Interfaces: `src/api/main.py` (`create_app()`, `app`), `src/api/deps.py` (`get_store`, `get_redis_client`, `get_clock`, `get_valid_symbol`), `src/api/errors.py` (`StockNotFound`), `src/api/rate_limit.py` (`RateLimitMiddleware`, `TIER_LIMITS`, `check_rate_limit`), `src/api/schemas.py`, `src/api/services/` (`StockService`, `SignalService`, `NewsService`, `NiftyService`, `ScreenerService`, `AnalysisService`), `src/api/routers/` (`stocks.py`, `nifty.py`, `screener.py`, `analysis.py`), `DataStore.get_latest_closes` / `get_fundamentals` / `get_latest_indicators`, `requirements-api.txt`, `scripts/api_smoke.sh`.
- Checklist: [x] A1 skeleton, [x] A2 stocks endpoints, [x] A3 signals, news & nifty endpoints, [x] A4 screener endpoint, [x] A5 rate limiting, [x] A6 async analysis endpoints, [x] A7 OpenAPI polish, OHLCV drill & smoke script
