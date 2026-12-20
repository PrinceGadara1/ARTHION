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
- **fundamentals**: `(symbol TEXT PK, pe_ratio, pb_ratio, market_cap, roe, debt_equity, revenue_growth NUMERIC, updated_at TIMESTAMPTZ)` (`0011_fundamentals_revenue_growth` adds nullable `revenue_growth`).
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
- Endpoints (all under `{API_PREFIX}` = `/api/v1`): `GET /health`, `GET /stocks`, `GET /stocks/{symbol}`, `GET /stocks/{symbol}/ohlcv`, `GET /stocks/{symbol}/similar?limit=5`, `GET /stocks/{symbol}/signal`, `GET /stocks/{symbol}/news`, `GET /nifty/prediction`, `GET /screener`, `POST /analysis/generate`, `GET /analysis/status/{task_id}`.
- Interfaces: `src/api/main.py` (`create_app()`, `app`), `src/api/deps.py` (`get_store`, `get_redis_client`, `get_clock`, `get_valid_symbol`), `src/api/errors.py` (`StockNotFound`), `src/api/rate_limit.py` (`RateLimitMiddleware`, `TIER_LIMITS`, `check_rate_limit`), `src/api/schemas.py`, `src/api/services/` (`StockService`, `SignalService`, `NewsService`, `NiftyService`, `ScreenerService`, `AnalysisService`), `src/api/routers/` (`stocks.py`, `nifty.py`, `screener.py`, `analysis.py`), `DataStore.get_latest_closes` / `get_fundamentals` / `get_latest_indicators`, `requirements-api.txt`, `scripts/api_smoke.sh`.
- Checklist: [x] A1 skeleton, [x] A2 stocks endpoints, [x] A3 signals, news & nifty endpoints, [x] A4 screener endpoint, [x] A5 rate limiting, [x] A6 async analysis endpoints, [x] A7 OpenAPI polish, OHLCV drill & smoke script, [x] F1 pool + health fix

## Step 3.2 — Auth, JWT & User Tiers (DONE except S7 load test)
- Rules: passwords hashed with bcrypt at `settings.BCRYPT_ROUNDS` (default `12`, never silently truncated; `>72` UTF-8 bytes rejected with `ValueError`); `JWT_SECRET` has no usable default (required, min 32 chars via `require_jwt_secret()`); emails normalized lowercase before storage/lookup; `users` is a plain PostgreSQL table (not a hypertable); `requirements-api.txt` holds `PyJWT`, `bcrypt`, `websockets` (`locust` goes in `requirements-loadtest.txt` in S7).
- **users** (migration `0010_users`): `(id BIGSERIAL PK, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, tier TEXT NOT NULL DEFAULT 'free' CHECK ('free'|'premium'), is_active BOOLEAN NOT NULL DEFAULT true, created_at TIMESTAMPTZ NOT NULL DEFAULT now())`.
- Interfaces: `docs/STEP_3_2_AUTH_STREAMING.md`, `src/auth/passwords.py` (`hash_password`, `verify_password`), `src/auth/tokens.py` (`TokenError`, `create_access_token`, `create_refresh_token`, `decode_token`, `revoke_access`, `is_revoked`, `rotate_refresh`), `src/api/routers/auth.py`, `src/api/routers/stream.py`, `src/api/deps.py` (`bearer_scheme`, `get_optional_user`, `require_user`, `require_user_metered`, `require_premium`), `src/api/rate_limit.py` (`get_client_identifier` IP-only, `check_daily_quota`), `src/streaming/publisher.py` (`PriceSource`, `YFinanceSource`, `is_nse_market_open`, `publish_once`, `run`), `src/streaming/hub.py` (`PriceHub`), `config/settings.py` (`JWT_SECRET`, `require_jwt_secret`, `JWT_ALGORITHM="HS256"`, `ACCESS_TOKEN_MINUTES=15`, `REFRESH_TOKEN_DAYS=7`, `BCRYPT_ROUNDS=12`, `FREE_DAILY_LIMIT=50`, `STREAM_POLL_SECONDS=15`, `WS_MAX_CONNECTIONS=200`, `WS_MAX_SYMBOLS_PER_CLIENT=10`, `WS_PING_INTERVAL_SECONDS=30`, `WS_PONG_TIMEOUT_SECONDS=60`, `WS_TICKET_TTL_SECONDS=30`, `WS_ALLOWED_ORIGINS`), `DataStore.create_user` / `get_user_by_email` / `get_user_by_id` / `set_user_tier`, `python main.py set-tier --email X --tier premium|free`, `python main.py stream-prices [--once] [--interval N] [--always]`.
- Endpoints (under `{API_PREFIX}` = `/api/v1`): `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `POST /auth/ws-ticket`, `GET /market/overview`. Root WS: `GET /ws/prices?ticket=<t>` or `?token=<access JWT>` `[&symbols=A,B]`.
- Route gating: `GET /health`, `/market/overview`, `/stocks`, `/stocks/{symbol}`, `/stocks/{symbol}/ohlcv`, `/stocks/{symbol}/news`, `/nifty/prediction` = public (100/min per IP); `GET /screener` = public (100/min per IP), `min_confidence` = `premium` (`403` otherwise); `GET /stocks/{symbol}/signal` = `require_user_metered` (free: `FREE_DAILY_LIMIT=50`/day IST on `quota:{user_id}:{YYYYMMDD}`, TTL 48h; premium: unlimited); `POST /analysis/generate` & `GET /analysis/status/{task_id}` = `require_premium` (5/hr cap keyed by `user:{id}`).
- Pub/sub & WS contract: publisher (`python main.py stream-prices`) runs separately from FastAPI; publishes JSON `{"symbol": str, "price": float, "ts": str}` for `NIFTY_50_TICKERS` and `INDEX_TICKERS` (`NIFTY50`, `SENSEX`, isolated `YFinanceIndexSource`) to Redis channel `prices:{SYMBOL}` (plural) and sets cache key `price:{SYMBOL}` (singular, TTL=60s) in one pipeline per cycle; skips fetches outside 09:15–15:30 IST trading days unless `--always`. `PriceHub` runs one shared async `psubscribe prices:*` listener in FastAPI lifespan (reconnect backoff 1s→30s). WS validates `?token=<access JWT>` before `accept()` (bad → close `1008`); accepts `VALID_SYMBOLS | INDEX_TICKERS` keys on `{"action":"subscribe"|"unsubscribe","symbols":[...]}` (REST `/stocks/{symbol}` stays `VALID_SYMBOLS`-only; bad symbols → `{"error":...}`, stays open), sends cached `price:{SYMBOL}` snapshot (`{"symbol","price","ts":null,"cached":true}`) on subscribe, sends `{"type":"ping"}` every 30s and drops after 60s idle.
- Checklist: [x] S0 setup, `users` migration, bcrypt passwords, `DataStore` user methods, `set-tier` CLI & tests, [x] S1 JWT tokens, Redis blacklist & single-use refresh rotation, [x] S2 auth router, deps & tests, [x] S3 route gating, IP-only limiter & IST daily quota, [x] S4 live price publisher & Redis pub/sub, [x] S5 `PriceHub`, `/ws/prices` & heartbeat, [x] S6 docs (`docs/STEP_3_2_AUTH_STREAMING.md`), smoke checks & `JWT_SECRET` lifespan check, [x] B1 ws-ticket, [x] B2 market overview, [x] B3 ws indices, [x] B4 fundamentals `revenue_growth` + 52-week range + `/stocks/{symbol}/similar`, [ ] S7 load test (`requirements-loadtest.txt` + `locust`)

## Phase 4 — Next.js 16 Frontend (in progress)
- **Stack**: Next.js 16, Node >= 20.9, React 19, Turbopack (default), `proxy.ts` not `middleware.ts`, async request APIs (`await cookies()`, `headers()`, `draftMode()`, `params`, `searchParams`), ESLint CLI (`eslint .` with `eslint.config.mjs` flat config; `next lint` removed).
- **Rule**: browser never calls FastAPI except `/ws/prices`; all REST requests go through the Next.js server (`src/lib/api.ts`).
- **Reminder**: backend `WS_ALLOWED_ORIGINS` must include `http://localhost:3000` so browser WebSocket connections pass the Origin check.
- **Env vars** (`frontend/.env.local.example`; real `frontend/.env.local` stays git-ignored):
  - `API_BASE_URL=http://localhost:8000/api/v1` (server-only, validated with `zod` in `src/lib/env.ts`; NO `NEXT_PUBLIC_` prefix).
  - `NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws/prices` (exposed to the browser for live prices).
- **Layout** (`frontend/`): `src/proxy.ts` (UX redirects + silent refresh; Node.js runtime), `src/app/` (root `layout.tsx`, `loading.tsx`, `error.tsx`, `globals.css`, `icon.svg`, `robots.ts`, `sitemap.ts`, `/` Markets, `/screener`, `/nifty`, `/status` smoke page, `(auth)/{login,register}/page.tsx`, protected `{portfolio,settings}/page.tsx`, BFF routes `api/auth/{login,register,logout,me,ws-ticket}/route.ts`, `api/market/overview/route.ts`), `src/components/` (`providers.tsx`, `AuthForm.tsx`, `shell/`, `markets/`), `src/stores/` (`price-store.ts`), `src/lib/` (`env.ts`, `api.ts`, `cookies.ts`, `session.ts` — `import "server-only"`; `auth-routes.ts`, `origin.ts`, `safe-next.ts`, `heat-color.ts`, `format.ts`, `ws/{backoff,useWebSocket}.ts`; `*.test.ts`), `src/types/api.d.ts` (generated via `npm run gen:api` from `http://localhost:8000/openapi.json`), `eslint.config.mjs`, `vitest.config.ts`.
- **Shell component tree** (`src/app/layout.tsx`): `ThemeProvider` (`next-themes`, `attribute="class"`, `defaultTheme="system"`, `enableSystem`) → skip link → `Topbar` (Server: brand link, `ThemeToggle` client leaf, `UserMenu` Server → `LogoutButton` client leaf) + `Sidebar` (Server, single responsive `<nav aria-label="Main">`: bottom tab bar `< md`, left sidebar `>= md` → `NavLink` client leaf) + `<main id="content">`.
- **First Load JS baseline (`/`)**: Next.js 16 Turbopack omits the legacy `First Load JS` table column from `next build`; measured from `.next/build-manifest.json` (`rootMainFiles` + `polyfillFiles`, 6 chunks) = **`544.6 kB` raw / `169.2 kB` gzip**. D1 post-`motion`: same `544.6 kB` raw / `169.2 kB` gzip on `rootMainFiles` + `polyfillFiles` (6 chunks); total `/` scripts transferred in Lighthouse mobile = **`629.7 kB` raw / `205.3 kB` transfer** (12 scripts).
- **Auth rules**: JWTs live only in httpOnly cookies (never JSON bodies or `localStorage`). POST BFF auth routes call `assertSameOrigin(request)` (foreign `Origin` → `403`). Redirects validate `?next=` via `safeNextPath`. Defence in depth: `proxy.ts` is UX only; every protected page/route handler must call `requireUser()` (`src/lib/session.ts`).
- **Single-use refresh & prefetch rule**: backend refresh tokens are single-use (`GETDEL`), so two concurrent refreshes log the user out. `src/proxy.ts` skips prefetch requests (`next-router-prefetch` or `purpose: prefetch`), refreshes once when `sx_access` is missing and `sx_refresh` exists, sets both cookies on the response, and forwards the fresh `cookie` header downstream (`NextResponse.next({ request: { headers } })`) so Server Components see the rotated token on the same render. `getUser()` never refreshes; Route Handlers use `withAuthRetry()`.
- **Cookie contract**:
  | Cookie | Value | HttpOnly | SameSite | Path | Secure | Max-Age |
  |---|---|---|---|---|---|---|
  | `sx_access` | Access JWT | `true` | `lax` | `/` | `NODE_ENV === "production"` | `expires_in` (`900s`) |
  | `sx_refresh` | Refresh JWT | `true` | `lax` | `/` | `NODE_ENV === "production"` | `604800s` (7d) |
- **WS client contract**: `useWebSocket` (`src/lib/ws/useWebSocket.ts`, backed by pure `createWsController` + `src/lib/ws/backoff.ts`) fetches a fresh single-use ticket via `POST /api/auth/ws-ticket` on every connect attempt (`401` → `auth_failed`), connects to `${NEXT_PUBLIC_WS_URL}?ticket=<t>`, sends `{"action":"subscribe","symbols":[...]}` on every `onopen`, answers `{"type":"ping"}` with `{"type":"pong"}`, handles close `1008` (1 fresh-ticket retry → `auth_failed`), `1013` (`>= 10s` delay), and other closes via `nextDelay` (`1s → 30s`, `±25%` jitter), reconnects on `online`/`visibilitychange`, and aborts/cleans up on unmount/StrictMode double-mount; `LivePriceProvider` writes ticks (ignoring `error`/`type` frames) into Zustand `usePriceStore`, and `IndexCards` reads per-symbol via `usePrice(symbol)`.
- **Step 4.1 — DONE** (`docs/STEP_4_1_FRONTEND.md`). Lighthouse mobile baseline (prod `next start -p 3001`): Perf `99`, A11y `100`, BP `100`, SEO `100` (`LCP 0.8 s`, `CLS 0`, `TBT 100 ms`). Final (post-SEO/JSON-LD/`poweredByHeader: false`): Perf `96`, A11y `100`, BP `100`, SEO `100` (`LCP 0.9 s`, `CLS 0`, `TBT 240 ms`). D1 (Ink & Saffron + `motion`): Perf `98`, A11y `100`, BP `100`, SEO `100` (`LCP 1.6 s`, `CLS 0.006`, `TBT 60 ms`, `FCP 1.6 s`, `SI 3.1 s`). S7 (`/stocks/RELIANCE`, `lightweight-charts` v5 lazy client island): Perf `96`, A11y `100`, BP `100`, SEO `100` (`LCP 1.6 s`, `CLS 0`, `TBT 190 ms`, `FCP 1.6 s`, `SI 3.1 s`, scripts `778.9 kB` raw / `254.5 kB` transfer).
- **Design system ("Ink & Saffron", dark-first)**:
  - Tokens (`frontend/src/app/globals.css`, space-separated RGB channels mapped via `rgb(var(--<tok>) / <alpha-value>)` in `tailwind.config.ts` so opacity modifiers like `bg-positive/10` work):
    | Token | Dark (`.dark`, default) | Light (`:root`, newsprint) |
    |---|---|---|
    | `--background` | `7 9 15` (`#07090f`) | `246 243 236` (`#f6f3ec`) |
    | `--foreground` | `243 241 236` (`#f3f1ec`) | `18 20 26` (`#12141a`) |
    | `--card` | `15 19 28` (`#0f131c`) | `252 250 245` (`#fcfaf5`) |
    | `--border` | `38 45 62` (`#262d3e`) | `221 214 199` (`#ddd6c7`) |
    | `--muted` | `148 160 184` (`#94a0b8`) | `87 83 74` (`#57534a`) |
    | `--accent` | `255 166 43` (`#ffa62b` saffron) | `154 82 0` (`#9a5200` dark saffron, AA) |
    | `--accent-foreground` | `7 9 15` (`#07090f`) | `252 250 245` (`#fcfaf5`) |
    | `--positive` | `34 197 139` (`#22c58b` mint) | `4 120 87` (`#047857`) |
    | `--negative` | `255 92 108` (`#ff5c6c` coral) | `194 37 58` (`#c2253a`) |
    | `--glow` | `124 92 255` (`#7c5cff` violet) | `91 61 245` (`#5b3df5`) |
    | `--mood` | `0` neutral / `1` up / `-1` down (`@property <number>`) | same |
  - Fonts: `font-sans` (`GeistVF.woff`, `next/font/local`), `font-mono` (`GeistMonoVF.woff`, `next/font/local`, use with `tabular-nums` for every number), `font-display` (`Instrument_Serif` 400 normal + italic, `next/font/google`).
  - Surface & shell: subtle inline-SVG film-grain overlay (`4%` dark / `3%` light, `pointer-events-none`), `AmbientBackground` (3 transform-only drifting aurora gradients + mood tint + rAF-throttled pointer spotlight hidden on touch/reduced motion), slim translucent `Topbar` (Instrument Serif italic wordmark `"Stock"` + saffron `"X"`), floating glass pill dock (`Sidebar`, bottom-centre mobile / left rail `md+`, spring hover magnify `1.12`, saffron glow active state).
  - Motion primitives (`src/components/motion/`, import from `"motion/react"`): `MotionProvider` (`<LazyMotion features={domAnimation} strict>` + `<MotionConfig reducedMotion="user">`), `AmbientBackground`, `MoodSetter`, `Reveal` (`delay`, `inView`), `Stagger` + `StaggerItem` (60 ms), `GlassCard` (Server, `backdrop-blur-md`, 1px gradient border, optional `hoverLift`), `AnimatedNumber` (`useSpring` → direct `textContent` via `formatForRoll`), `Pulse` (LIVE ring).
  - Motion rules: always use `m.*` components (never `motion.*`); animate only `transform` and `opacity`; always honour `prefers-reduced-motion`; keep Server Components for anything non-interactive.
- **Charting rule (`PriceChart`, `lightweight-charts` v5)**: call `setData` **strictly once** during chart initialization; never call `setData` after init (live ticks use `series.update()` via pure `applyTick`, theme switches use `applyOptions()`, and MACD/RSI pane toggles use `pane.setVisible()`). Never reset the visible range on ticks — rely on `shiftVisibleRangeOnNewBar: true` so right-edge users auto-scroll while zoomed/scrolled users keep their viewport.
- Checklist: [x] S0 Next.js 14 scaffold, deps, env validation, OpenAPI types, `apiFetch` + `ApiError` test, `/health` smoke page, [x] S0.1 upgrade to Next.js 16 + React 19 + ESLint 9 flat config, [x] S1 httpOnly cookie BFF auth (`login`, `register`, `logout`, `me`), `AuthForm`, `safeNextPath`, `assertSameOrigin`, `requireUser()` + unit tests, [x] S2 `src/proxy.ts` silent refresh & prefetch skip, `withAuthRetry`, `/api/auth/ws-ticket`, protected `/portfolio` & `/settings` pages + unit tests, [x] S3 navigation shell, dark mode tokens, Inter font, `/status` move, `/`, `/screener`, `/nifty` placeholders, `loading.tsx` & `error.tsx`, [x] S4 Markets Overview page (`/`, `api/market/overview`, `markets/*`, `heat-color`, `format`, QueryClientProvider, tests), [x] S5 Live WS index prices (`backoff`, `useWebSocket`, `price-store`, `LivePriceProvider`, live `IndexCards`, fake-WS tests), [x] S6 SEO metadata, `icon.svg`, `robots.ts`, `sitemap.ts`, JSON-LD, Lighthouse > 90 & `docs/STEP_4_1_FRONTEND.md`, [x] H1 timeouts + logout revoke, [x] D0 Ink & Saffron design system + motion primitives + floating dock, [x] D1 Markets page restyle + MoodSetter + motion choreography, [x] S7 `/stocks/[symbol]` page + hero + `lightweight-charts` v5 candlestick chart + `sma()`, [x] S8 MACD/RSI sub-panes + `ema`/`macd`/`rsi` + `applyTick` + live `series.update()`
