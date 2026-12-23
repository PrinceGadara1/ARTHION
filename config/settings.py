"""
config/settings.py

Single source of truth for paths, tickers, and constants used across the
pipeline. Every other script imports from here instead of hardcoding values.
"""

from pathlib import Path
import json
import math
import os
from typing import Iterable
from urllib.parse import quote, unquote, urlparse, urlunparse

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present.
# override=False guarantees that real environment variables set in the shell
# or deployment environment always take precedence over values defined in .env.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SUMMARY_DATA_DIR = DATA_DIR / "summary"
SNAPSHOT_DIR = DATA_DIR / "snapshots"        # Step 1.2: daily OHLCV+news JSON snapshots
LOG_DIR = PROJECT_ROOT / "logs"

for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, SUMMARY_DATA_DIR, SNAPSHOT_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# NIFTY 50 tickers (yfinance format: NSE symbol + ".NS")
#
# NOTE: index composition changes over time (the roadmap explicitly flags
# survivorship bias as a limitation). This list reflects a recent NIFTY 50
# composition as of writing — verify against the live NSE list before
# relying on it for anything beyond learning/building.
# ---------------------------------------------------------------------------
NIFTY_50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS", "BHARTIARTL.NS", "BSE.NS", "CIPLA.NS",
    "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS",
    "INFY.NS", "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS",
    "KOTAKBANK.NS", "LT.NS", "M&M.NS", "MARUTI.NS",
    "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS",
    "TCS.NS", "TECHM.NS", "TITAN.NS", "TMPV.NS",
    "TRENT.NS", "ULTRACEMCO.NS",
]

# ---------------------------------------------------------------------------
# Download parameters
# ---------------------------------------------------------------------------
HISTORY_PERIOD = "5y"          # 5 years of daily data, per the mini-project spec
HISTORY_INTERVAL = "1d"
DOWNLOAD_RETRY_ATTEMPTS = 3
DOWNLOAD_RETRY_DELAY_SECONDS = 5

# ---------------------------------------------------------------------------
# Analytics parameters
# ---------------------------------------------------------------------------
SMA_WINDOWS = [20, 50, 200]
ROLLING_VOLATILITY_WINDOW = 30
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE_ANNUAL = 0.07   # current Indian government bond rate, per roadmap

# ---------------------------------------------------------------------------
# Step 1.2 — News scraping
#
# NOTE: RSS feed URLs change over time and sites occasionally restructure.
# Verify these resolve before relying on them; treat this list as a
# starting point, not a guarantee.
# ---------------------------------------------------------------------------
RSS_FEEDS = [    ## RSS=Really Simple Syndication= web technology that automatically delivers updates from 
                 ## your favorite websites, blogs, or podcasts into one centralized inbox. 
    {
        "source": "Moneycontrol",
        "url": "https://www.moneycontrol.com/rss/MCtopnews.xml",
    },
    {
        "source": "ET Markets",
        "url": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    },
    {
        "source": "Business Standard",
        "url": "https://www.business-standard.com/rss/markets-106.rss",
    },
    {
        "source": "Livemint",
        "url": "https://www.livemint.com/rss/markets",
    },
    {
        "source": "The Hindu BusinessLine",
        "url": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    },
]

NEWS_RETRY_ATTEMPTS = 4
NEWS_RETRY_BASE_DELAY_SECONDS = 1   # exponential backoff: 1s, 2s, 4s, 8s
NEWS_REQUEST_TIMEOUT_SECONDS = 10

# Minimal company-name -> ticker whitelist for the regex-based ticker-mention
# extractor (stretch goal). News text says "Reliance Industries", not
# "RELIANCE.NS" — this maps common name variants to the correct ticker.
# Deliberately partial (NIFTY 50 only, common variants only) — expand as
# you encounter real article text that doesn't match.
COMPANY_NAME_TO_TICKER = {
    "reliance industries": "RELIANCE", "reliance": "RELIANCE",
    "tata consultancy services": "TCS", "tcs": "TCS",
    "hdfc bank": "HDFCBANK",
    "infosys": "INFY",
    "icici bank": "ICICIBANK",
    "itc": "ITC",
    "state bank of india": "SBIN", "sbi": "SBIN",
    "bharti airtel": "BHARTIARTL", "airtel": "BHARTIARTL",
    "kotak mahindra bank": "KOTAKBANK", "kotak bank": "KOTAKBANK",
    "larsen & toubro": "LT", "larsen and toubro": "LT", "l&t": "LT",
    "axis bank": "AXISBANK",
    "asian paints": "ASIANPAINT",
    "maruti suzuki": "MARUTI", "maruti": "MARUTI",
    "sun pharma": "SUNPHARMA", "sun pharmaceutical": "SUNPHARMA",
    "hcl technologies": "HCLTECH", "hcltech": "HCLTECH",
    "ultratech cement": "ULTRACEMCO",
    "titan company": "TITAN", "titan": "TITAN",
    "bajaj finance": "BAJFINANCE",
    "bharat electronics": "BEL",
    "bse ltd": "BSE", "bse limited": "BSE", "bse india": "BSE",
    "eternal": "ETERNAL", "zomato": "ETERNAL",
    "interglobe aviation": "INDIGO", "indigo": "INDIGO",
    "jio financial services": "JIOFIN", "jio financial": "JIOFIN", "jiofin": "JIOFIN",
    "max healthcare": "MAXHEALTH",
    "shriram finance": "SHRIRAMFIN",
    "trent": "TRENT",
    "tata motors passenger vehicles": "TMPV",
    "tmpv": "TMPV",
    "tata motors": "TMPV",  # post-Nov-2025 "Tata Motors" can also mean TMCV (CV demerger)
    "tata steel": "TATASTEEL",
    "ntpc": "NTPC",
    "power grid corporation": "POWERGRID", "power grid": "POWERGRID",
    "adani enterprises": "ADANIENT",
    "adani ports": "ADANIPORTS",
    "coal india": "COALINDIA",
    "hindustan unilever": "HINDUNILVR", "hul": "HINDUNILVR",
    "nestle india": "NESTLEIND", "nestle": "NESTLEIND",
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ---------------------------------------------------------------------------
# Step 1.3 & 1.4 — Database connections & Secrets
#
# Read from environment variables. Host defaults match docker-compose host
# port mappings (PostgreSQL/TimescaleDB on 5433, MongoDB on 27018, Redis on 6379).
# Inside containers, override via env vars (e.g. POSTGRES_HOST=timescaledb,
# POSTGRES_PORT=5432, MONGO_URI=mongodb://...mongo:27017, REDIS_HOST=redis).
# ---------------------------------------------------------------------------

# PostgreSQL / TimescaleDB
# Inside Docker containers, TIMESCALE_HOST=timescaledb and TIMESCALE_PORT=5432
# override the host-side defaults (localhost:5433).
TIMESCALE_HOST    = os.getenv("TIMESCALE_HOST") or os.getenv("POSTGRES_HOST", "localhost")
TIMESCALE_PORT    = int(os.getenv("TIMESCALE_PORT") or os.getenv("POSTGRES_PORT", "5433"))
POSTGRES_HOST     = TIMESCALE_HOST
POSTGRES_PORT     = TIMESCALE_PORT
POSTGRES_DB       = os.getenv("POSTGRES_DB", "stockx")
POSTGRES_USER     = os.getenv("POSTGRES_USER", "stockx_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "changeme")

# MongoDB
# Single source of truth: MONGO_USER, MONGO_PASSWORD, MONGO_HOST, and MONGO_PORT.
# When MONGO_URI is unset, it is derived from those components with URL-encoded
# credentials so docker-compose.yml (MONGO_INITDB_ROOT_*) and the app never diverge.
# An explicit MONGO_URI (e.g. MongoDB Atlas) is supported; inside Docker containers,
# MONGO_HOST=mongo and MONGO_PORT=27017 rewrite its host:port while preserving
# credentials. If both explicit MONGO_URI credentials and MONGO_USER/MONGO_PASSWORD
# are supplied and disagree, import fails fast without exposing secrets.
_DEFAULT_MONGO_USER = "stockx_user"
_DEFAULT_MONGO_PASSWORD = "changeme"
_DEFAULT_MONGO_HOST = "localhost"
_DEFAULT_MONGO_PORT = 27018


def _resolve_mongo_config() -> tuple[str, str, str, int, str]:
    """
    Resolve MongoDB credentials, host, port, and connection URI from env vars.

    Returns:
        Tuple of (user, password, host, port, uri).

    Raises:
        ValueError: If MONGO_URI is invalid, MONGO_PORT is non-integer, or
            explicit MONGO_URI credentials disagree with MONGO_USER/MONGO_PASSWORD.
            Error messages never include password values.
    """
    env_user = os.getenv("MONGO_USER", "").strip()
    env_password = os.getenv("MONGO_PASSWORD", "")
    env_host = os.getenv("MONGO_HOST", "").strip()
    env_port = os.getenv("MONGO_PORT", "").strip()
    raw_uri = os.getenv("MONGO_URI", "").strip()

    try:
        port = int(env_port) if env_port else _DEFAULT_MONGO_PORT
    except ValueError:
        raise ValueError(f"Invalid MONGO_PORT: {env_port!r}") from None

    if not raw_uri:
        user = env_user or _DEFAULT_MONGO_USER
        password = env_password if env_password != "" else _DEFAULT_MONGO_PASSWORD
        host = env_host or _DEFAULT_MONGO_HOST
        encoded_user = quote(user, safe="")
        encoded_password = quote(password, safe="")
        uri = f"mongodb://{encoded_user}:{encoded_password}@{host}:{port}"
        return user, password, host, port, uri

    try:
        parsed = urlparse(raw_uri)
    except ValueError:
        raise ValueError("Invalid MONGO_URI format") from None

    if parsed.scheme not in ("mongodb", "mongodb+srv") or not parsed.netloc:
        raise ValueError("MONGO_URI must use mongodb:// or mongodb+srv:// with a valid host")

    uri_user = unquote(parsed.username) if parsed.username is not None else None
    uri_password = unquote(parsed.password) if parsed.password is not None else None

    if env_user and uri_user != env_user:
        raise ValueError(
            "MongoDB credential mismatch: MONGO_USER disagrees with username in MONGO_URI"
        )
    if env_password != "" and uri_password != env_password:
        raise ValueError(
            "MongoDB credential mismatch: MONGO_PASSWORD disagrees with password in MONGO_URI"
        )

    user = env_user or (uri_user if uri_user is not None else _DEFAULT_MONGO_USER)
    password = (
        env_password
        if env_password != ""
        else (uri_password if uri_password is not None else _DEFAULT_MONGO_PASSWORD)
    )

    try:
        parsed_port = parsed.port
    except ValueError:
        parsed_port = None

    if env_host or env_port:
        if "@" in parsed.netloc:
            userinfo, _, _ = parsed.netloc.rpartition("@")
            auth_prefix = f"{userinfo}@"
        else:
            auth_prefix = ""

        target_host = env_host or (parsed.hostname or _DEFAULT_MONGO_HOST)
        if ":" in target_host and not target_host.startswith("["):
            target_host = f"[{target_host}]"

        if env_port:
            port_suffix = f":{port}"
        elif parsed_port:
            port_suffix = f":{parsed_port}"
        else:
            port_suffix = ""

        uri = urlunparse(parsed._replace(netloc=f"{auth_prefix}{target_host}{port_suffix}"))
        host = env_host or (parsed.hostname or _DEFAULT_MONGO_HOST)
        effective_port = port if env_port else (parsed_port or _DEFAULT_MONGO_PORT)
    else:
        uri = raw_uri
        host = parsed.hostname or _DEFAULT_MONGO_HOST
        effective_port = parsed_port or _DEFAULT_MONGO_PORT

    return user, password, host, effective_port, uri


MONGO_USER, MONGO_PASSWORD, MONGO_HOST, MONGO_PORT, MONGO_URI = _resolve_mongo_config()
MONGO_DB  = os.getenv("MONGO_DB", "stockx")
MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "3000"))

# Redis
REDIS_HOST     = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT     = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB       = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "changeme")

# Cache TTLs (seconds) — used by RedisCache
# The roadmap's 60s/30s TTLs would expire right after market close and are kept
# for the live DAG (nse_live_quotes). The end-of-day DAG uses REDIS_EOD_TTL (18h).
PRICE_TTL_SECONDS = int(os.getenv("PRICE_TTL_SECONDS", "60"))
INDEX_TTL_SECONDS = int(os.getenv("INDEX_TTL_SECONDS", "30"))
REDIS_EOD_TTL     = int(os.getenv("REDIS_EOD_TTL", str(18 * 3600)))  # 18 hours

# ---------------------------------------------------------------------------
# Data Quality & Validation (Step 1.4)
# ---------------------------------------------------------------------------
MIN_SYMBOL_COVERAGE = float(os.getenv("MIN_SYMBOL_COVERAGE", "0.9"))

# ---------------------------------------------------------------------------
# Notifications & Alerting Secrets (Telegram, SMTP Email, Console)
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

SMTP_HOST     = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT     = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER     = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_ALERT_TO = os.getenv("SMTP_ALERT_TO", "")

_DEFAULT_ALERT_CHANNELS = "telegram,email,console"
ALERT_CHANNELS: list[str] = [
    ch.strip() for ch in os.getenv("ALERT_CHANNELS", _DEFAULT_ALERT_CHANNELS).split(",") if ch.strip()
]


def require_secrets(names: Iterable[str] | str) -> None:
    """
    Validate that required secret/environment variables are present and non-empty.

    This helper is intentionally NOT called at import time so that development,
    offline tests, and components not using alerts can load settings without
    requiring production credentials. Call this explicitly inside components
    that require specific secrets before using them.

    Args:
        names: List or iterable of environment variable names to validate.

    Raises:
        ValueError: If one or more variables are missing or empty, naming
                    all missing variables in the error message.
    """
    if isinstance(names, str):
        names = [names]

    missing = [name for name in names if not os.getenv(name, "").strip()]
    if missing:
        raise ValueError(
            f"Missing required secrets: {', '.join(missing)}"
        )


# ---------------------------------------------------------------------------
# Step 1.4 — Automated Pipeline Scheduler
#
# SCHEDULER_CRON_EXPRESSION uses standard 5-field cron syntax (minute hour
# day-of-month month day-of-week).  Default "30 6 * * 1-5" = 06:30 IST on
# weekdays — before NSE opens at 09:15 so fresh data is ready for analysts.
# Change only in .env; do not hardcode market timings in source files.
#
# PIPELINE_STAGES controls which stages run on each trigger.  Remove a name
# to disable that stage without touching code.
# ---------------------------------------------------------------------------
SCHEDULER_CRON_EXPRESSION    = os.getenv("SCHEDULER_CRON", "30 6 * * 1-5")
SCHEDULER_TIMEZONE           = os.getenv("SCHEDULER_TIMEZONE", "Asia/Kolkata")
SCHEDULER_MISFIRE_GRACE_SECONDS = int(os.getenv("SCHEDULER_MISFIRE_GRACE", "3600"))

_DEFAULT_STAGES = "download_ohlcv,compute_indicators,build_snapshot,load_to_db,fetch_fundamentals"
PIPELINE_STAGES: list[str] = os.getenv("PIPELINE_STAGES", _DEFAULT_STAGES).split(",")


def get_sqlalchemy_url() -> str:
    """
    Build a SQLAlchemy database URL from the individual settings above.

    Returns a postgresql+psycopg2:// URL so callers never have to
    construct connection strings themselves — changing any credential
    only requires editing .env, not hunting through source files.
    """
    return (
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )


# ---------------------------------------------------------------------------
# Step 2.1 — NLP & Sentiment Analysis
# ---------------------------------------------------------------------------
# Do not mkdir HF_CACHE_DIR on import so Airflow / non-ML processes never fail on read-only paths.
HF_CACHE_DIR = Path(os.getenv("HF_CACHE_DIR", str(PROJECT_ROOT / "models" / "hf_cache")))
FINBERT_MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert")
NLP_BATCH_SIZE = int(os.getenv("NLP_BATCH_SIZE", "32"))
NLP_MAX_LENGTH = int(os.getenv("NLP_MAX_LENGTH", "128"))
NLP_DEVICE = os.getenv("NLP_DEVICE", "auto")
SENTIMENT_HALF_LIFE_HOURS = float(os.getenv("SENTIMENT_HALF_LIFE_HOURS", "6"))
SENTIMENT_LOOKBACK_HOURS = int(os.getenv("SENTIMENT_LOOKBACK_HOURS", "48"))
SENTIMENT_AS_OF_TIME = os.getenv("SENTIMENT_AS_OF_TIME", "15:30")

# ---------------------------------------------------------------------------
# Step 2.2 — Time-series modelling
# ---------------------------------------------------------------------------
FORECAST_HORIZON_DAYS = int(os.getenv("FORECAST_HORIZON_DAYS", "1"))
WF_RETRAIN_EVERY_DAYS = int(os.getenv("WF_RETRAIN_EVERY_DAYS", "60"))
WF_TRAIN_WINDOW_DAYS  = int(os.getenv("WF_TRAIN_WINDOW_DAYS", "1000"))  # rolling, trading days
WF_GAP_DAYS           = int(os.getenv("WF_GAP_DAYS", "1"))
WF_TEST_START         = os.getenv("WF_TEST_START", "2022-01-01")
WF_TEST_END           = os.getenv("WF_TEST_END", "2024-12-31")
HOLDOUT_START         = os.getenv("HOLDOUT_START", "2025-01-01")
SEQ_LEN               = int(os.getenv("SEQ_LEN", "30"))
LSTM_NUM_THREADS      = int(os.getenv("LSTM_NUM_THREADS", "6"))
LSTM_MAX_EPOCHS       = int(os.getenv("LSTM_MAX_EPOCHS", "15"))
LSTM_BATCH_SIZE       = int(os.getenv("LSTM_BATCH_SIZE", "512"))
COST_BPS_PER_SIDE     = float(os.getenv("COST_BPS_PER_SIDE", "10.0"))  # assumption to revisit
RANDOM_SEED           = int(os.getenv("RANDOM_SEED", "42"))
BACKFILL_PERIOD       = os.getenv("BACKFILL_PERIOD", "10y")
NIFTY_INDEX_TICKER    = os.getenv("NIFTY_INDEX_TICKER", "^NSEI")

# demerger, pre-demerger series is a different company
SYMBOL_HISTORY_START: dict[str, str] = {
    "TMPV": "2025-10-14",
}

NIFTY_50_SECTORS: dict[str, str] = {
    "ADANIENT":   "Metals & Mining",
    "ADANIPORTS": "Infrastructure",
    "APOLLOHOSP": "Healthcare",
    "ASIANPAINT": "Consumer Durables",
    "AXISBANK":   "Financial Services",
    "BAJAJ-AUTO": "Automobile",
    "BAJFINANCE": "Financial Services",
    "BAJAJFINSV": "Financial Services",
    "BEL":        "Capital Goods",
    "BHARTIARTL": "Telecom",
    "BSE":        "Financial Services",
    "CIPLA":      "Healthcare",
    "COALINDIA":  "Energy",
    "DRREDDY":    "Healthcare",
    "EICHERMOT":  "Automobile",
    "ETERNAL":    "Consumer Services",
    "GRASIM":     "Materials",
    "HCLTECH":    "IT",
    "HDFCBANK":   "Financial Services",
    "HDFCLIFE":   "Financial Services",
    "HINDALCO":   "Metals & Mining",
    "HINDUNILVR": "FMCG",
    "ICICIBANK":  "Financial Services",
    "INDIGO":     "Services",
    "INFY":       "IT",
    "ITC":        "FMCG",
    "JIOFIN":     "Financial Services",
    "JSWSTEEL":   "Metals & Mining",
    "KOTAKBANK":  "Financial Services",
    "LT":         "Infrastructure",
    "M&M":        "Automobile",
    "MARUTI":     "Automobile",
    "MAXHEALTH":  "Healthcare",
    "NESTLEIND":  "FMCG",
    "NTPC":       "Utilities",
    "ONGC":       "Energy",
    "POWERGRID":  "Utilities",
    "RELIANCE":   "Energy",
    "SBILIFE":    "Financial Services",
    "SBIN":       "Financial Services",
    "SHRIRAMFIN": "Financial Services",
    "SUNPHARMA":  "Healthcare",
    "TATACONSUM": "FMCG",
    "TATASTEEL":  "Metals & Mining",
    "TCS":        "IT",
    "TECHM":      "IT",
    "TITAN":      "Consumer Durables",
    "TMPV":       "Automobile",
    "TRENT":      "Consumer Services",
    "ULTRACEMCO": "Materials",
}

# ---------------------------------------------------------------------------
# Step 2.3 — Signals & risk
# ---------------------------------------------------------------------------
SIGNAL_HORIZON_DAYS       = int(os.getenv("SIGNAL_HORIZON_DAYS", "5"))
SIGNAL_THRESHOLD          = float(os.getenv("SIGNAL_THRESHOLD", "0.02"))
SIGNAL_GAP_DAYS           = int(os.getenv("SIGNAL_GAP_DAYS", "5"))
SIGNAL_TUNE_END           = os.getenv("SIGNAL_TUNE_END", "2021-12-31")
SIGNAL_TEST_YEAR          = int(os.getenv("SIGNAL_TEST_YEAR", "2023"))
OPTUNA_N_TRIALS           = int(os.getenv("OPTUNA_N_TRIALS", "40"))
OPTUNA_N_FOLDS            = int(os.getenv("OPTUNA_N_FOLDS", "3"))
LGBM_NUM_THREADS          = int(os.getenv("LGBM_NUM_THREADS", "6"))
SIGNAL_MODEL_NAME         = os.getenv("SIGNAL_MODEL_NAME", "lgbm_signal")
SIGNAL_RETRAIN_MAX_AGE_DAYS = int(os.getenv("SIGNAL_RETRAIN_MAX_AGE_DAYS", "30"))
SIGNAL_CALIBRATION        = os.getenv("SIGNAL_CALIBRATION", "prior_temp").strip().lower()
SIGNAL_MIN_PRED_SHARE     = float(os.getenv("SIGNAL_MIN_PRED_SHARE", "0.03"))

if SIGNAL_CALIBRATION not in ("prior_temp", "isotonic"):
    raise ValueError(
        f"Invalid SIGNAL_CALIBRATION={SIGNAL_CALIBRATION!r}; expected 'prior_temp' or 'isotonic'"
    )

_DEFAULT_RISK_WEIGHTS = {"vol": 0.30, "beta": 0.25, "mdd": 0.25, "neg_sent": 0.20}
_raw_risk_weights = os.getenv("RISK_WEIGHTS", "").strip()
RISK_WEIGHTS: dict[str, float] = (
    {k: float(v) for k, v in json.loads(_raw_risk_weights).items()}
    if _raw_risk_weights
    else dict(_DEFAULT_RISK_WEIGHTS)
)
if not math.isclose(sum(RISK_WEIGHTS.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
    raise ValueError(f"RISK_WEIGHTS must sum to 1.0, got {sum(RISK_WEIGHTS.values())}")

_DEFAULT_RISK_BANDS: dict[str, tuple[float, float]] = {
    "vol": (0.10, 0.50),
    "beta": (0.5, 1.5),
    "mdd": (0.05, 0.40),
    "neg_sent": (0.0, 0.5),
}
_raw_risk_bands = os.getenv("RISK_BANDS", "").strip()
RISK_BANDS: dict[str, tuple[float, float]] = (
    {k: (float(v[0]), float(v[1])) for k, v in json.loads(_raw_risk_bands).items()}
    if _raw_risk_bands
    else dict(_DEFAULT_RISK_BANDS)
)

_raw_risk_cuts = os.getenv("RISK_RATING_CUTS", "33,66").strip()
_parsed_cuts = [int(x.strip()) for x in _raw_risk_cuts.split(",") if x.strip()]
if len(_parsed_cuts) != 2:
    raise ValueError(f"RISK_RATING_CUTS must have 2 values, got {_parsed_cuts}")
RISK_RATING_CUTS: tuple[int, int] = (_parsed_cuts[0], _parsed_cuts[1])

NEG_SENT_THRESHOLD        = float(os.getenv("NEG_SENT_THRESHOLD", "-0.1"))
RISK_MIN_HISTORY_DAYS     = int(os.getenv("RISK_MIN_HISTORY_DAYS", "252"))
# Do not mkdir FII_DII_DIR on import so Airflow / non-ML processes never fail on read-only paths.
FII_DII_DIR               = Path(os.getenv("FII_DII_DIR", str(DATA_DIR / "raw" / "fii_dii")))
SEBI_DISCLAIMER           = os.getenv(
    "SEBI_DISCLAIMER",
    "This is not investment advice. AI predictions are probabilistic.",
)

if SIGNAL_HORIZON_DAYS < 1 or SIGNAL_GAP_DAYS < SIGNAL_HORIZON_DAYS:
    raise ValueError(
        f"Invalid signal config: SIGNAL_HORIZON_DAYS={SIGNAL_HORIZON_DAYS} must be >= 1 "
        f"and SIGNAL_GAP_DAYS={SIGNAL_GAP_DAYS} must be >= SIGNAL_HORIZON_DAYS"
    )

# ---------------------------------------------------------------------------
# Step 2.4 — RAG + LLM
# ---------------------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
# Do not mkdir CHROMA_DIR on import so Airflow / non-ML processes never fail on read-only paths.
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma")))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "news_chunks")
RAG_CHUNK_TOKENS = int(os.getenv("RAG_CHUNK_TOKENS", "512"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "10"))
RAG_LOOKBACK_DAYS = int(os.getenv("RAG_LOOKBACK_DAYS", "14"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "700"))
LLM_THINKING_LEVEL = os.getenv("LLM_THINKING_LEVEL", "minimal")
LLM_CONTEXT_MAX_CHARS = int(os.getenv("LLM_CONTEXT_MAX_CHARS", "6000"))
LLM_DAILY_MAX_CALLS = int(os.getenv("LLM_DAILY_MAX_CALLS", "150"))
LLM_MIN_SECONDS_BETWEEN_CALLS = float(os.getenv("LLM_MIN_SECONDS_BETWEEN_CALLS", "7"))
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
ANALYSIS_CACHE_TTL_DAYS = int(os.getenv("ANALYSIS_CACHE_TTL_DAYS", "7"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Macro series for NIFTY next-day forecasting (Step 2.4-S8).
MACRO_SERIES_TICKERS: dict[str, str] = {
    "SPX": "^GSPC",
    "INDIAVIX": "^INDIAVIX",
    "USDINR": "INR=X",
    "BRENT": "BZ=F",
}
# Per-series 1-day jump validation limits; INDIAVIX allows up to 70% (real +65.6% spike on 2025-04-07).
MACRO_JUMP_LIMITS: dict[str, float] = {
    "SPX": 0.25,
    "USDINR": 0.25,
    "BRENT": 0.25,
    "INDIAVIX": 0.70,
}

# Conglomerate / group aliases for RAG query ticker expansion (Step 2.4-S3).
# Every symbol here must exist in NIFTY_50_TICKERS (without .NS).
GROUP_ALIASES: dict[str, list[str]] = {
    "ADANI": ["ADANIENT", "ADANIPORTS"],
    "TATA": ["TCS", "TATACONSUM", "TMPV", "TATASTEEL", "TITAN"],
    "HDFC": ["HDFCBANK", "HDFCLIFE"],
}

# ---------------------------------------------------------------------------
# Runtime Environment & Production Safety
# ---------------------------------------------------------------------------
ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
DOMAIN = os.getenv("DOMAIN", "").strip()
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "").strip()
INTERNAL_API_KEY_MIN_LENGTH = 32


def is_production() -> bool:
    """Return True when running in production mode."""
    return ENVIRONMENT in ("production", "prod")


_WEAK_SECRET_VALUES: frozenset[str] = frozenset({
    "changeme",
    "change_me",
    "default",
    "password",
    "secret",
    "admin",
    "airflow",
    "stockx-airflow-jwt-secret",
    "arthion-airflow-jwt-secret",
})


def _is_weak_secret(value: str) -> bool:
    """Return True if a secret is empty, a known default, or a placeholder."""
    cleaned = value.strip().lower()
    if not cleaned:
        return True
    if cleaned in _WEAK_SECRET_VALUES:
        return True
    return "changeme" in cleaned or "change_me" in cleaned


def _origins_from_domain(domain: str) -> list[str]:
    """Derive allowed HTTP(S) origin(s) from Caddy's ``DOMAIN`` setting."""
    cleaned = domain.strip().rstrip("/")
    if not cleaned:
        return []
    if cleaned.startswith(":"):
        port = cleaned[1:]
        if port == "80":
            return ["http://localhost", "http://127.0.0.1"]
        return [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    if cleaned.startswith(("http://", "https://")):
        return [cleaned]
    return [f"https://{cleaned}"]


# ---------------------------------------------------------------------------
# Step 3.1 — FastAPI Serving Layer
# ---------------------------------------------------------------------------
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")
API_RATE_LIMIT_PER_MIN = int(os.getenv("API_RATE_LIMIT_PER_MIN", "100"))
AUTH_LOGIN_RATE_LIMIT_PER_MIN = int(os.getenv("AUTH_LOGIN_RATE_LIMIT_PER_MIN", "10"))
AUTH_REGISTER_RATE_LIMIT_PER_MIN = int(os.getenv("AUTH_REGISTER_RATE_LIMIT_PER_MIN", "5"))
_DEFAULT_API_CORS_ORIGINS = (
    "http://localhost,http://localhost:3000,http://localhost:5173,http://localhost:8000"
)
_raw_api_cors_origins = os.getenv("API_CORS_ORIGINS", "").strip()
_domain_origins = _origins_from_domain(DOMAIN)
if _raw_api_cors_origins:
    API_CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in _raw_api_cors_origins.split(",")
        if origin.strip()
    ]
elif _domain_origins:
    API_CORS_ORIGINS = list(_domain_origins)
else:
    API_CORS_ORIGINS = [
        origin.strip()
        for origin in _DEFAULT_API_CORS_ORIGINS.split(",")
        if origin.strip()
    ]
API_STALE_DAYS = int(os.getenv("API_STALE_DAYS", "5"))
MARKET_OVERVIEW_CACHE_TTL = int(os.getenv("MARKET_OVERVIEW_CACHE_TTL", "30"))
INDEX_DAILY_CACHE_TTL = int(os.getenv("INDEX_DAILY_CACHE_TTL", "300"))
NIFTY_MACRO_CACHE_TTL = int(os.getenv("NIFTY_MACRO_CACHE_TTL", "300"))
SENSEX_INDEX_TICKER = os.getenv("SENSEX_INDEX_TICKER", "^BSESN")
INDEX_TICKERS: dict[str, str] = {
    "NIFTY50": NIFTY_INDEX_TICKER,
    "SENSEX": SENSEX_INDEX_TICKER,
}
_raw_api_keys = os.getenv("API_KEYS", "").strip()
API_KEYS: frozenset[str] = frozenset(
    k.strip() for k in _raw_api_keys.split(",") if k.strip()
)

# ---------------------------------------------------------------------------
# Step 3.2 — Auth, JWT & User Tiers
# ---------------------------------------------------------------------------
# Required (min 32 chars, no usable default). Leave unset only for non-auth
# processes/tests; callers issuing or verifying JWTs must call require_jwt_secret().
JWT_MIN_SECRET_LENGTH = 32
JWT_SECRET = os.getenv("JWT_SECRET", "")
if JWT_SECRET and len(JWT_SECRET) < JWT_MIN_SECRET_LENGTH:
    raise ValueError(
        f"JWT_SECRET must be at least {JWT_MIN_SECRET_LENGTH} characters long"
    )
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "15"))
REFRESH_TOKEN_DAYS = int(os.getenv("REFRESH_TOKEN_DAYS", "7"))
BCRYPT_ROUNDS = int(os.getenv("BCRYPT_ROUNDS", "12"))
FREE_DAILY_LIMIT = int(os.getenv("FREE_DAILY_LIMIT", "50"))
STREAM_POLL_SECONDS = int(os.getenv("STREAM_POLL_SECONDS", "15"))
WS_MAX_CONNECTIONS = int(os.getenv("WS_MAX_CONNECTIONS", "200"))
WS_MAX_SYMBOLS_PER_CLIENT = int(os.getenv("WS_MAX_SYMBOLS_PER_CLIENT", "10"))
WS_PING_INTERVAL_SECONDS = int(os.getenv("WS_PING_INTERVAL_SECONDS", "30"))
WS_PONG_TIMEOUT_SECONDS = int(os.getenv("WS_PONG_TIMEOUT_SECONDS", "60"))
WS_TICKET_TTL_SECONDS = int(os.getenv("WS_TICKET_TTL_SECONDS", "30"))
_raw_ws_origins = os.getenv("WS_ALLOWED_ORIGINS", "").strip()
WS_ALLOWED_ORIGINS: list[str] = (
    [origin.strip() for origin in _raw_ws_origins.split(",") if origin.strip()]
    if _raw_ws_origins
    else list(API_CORS_ORIGINS)
)


def require_jwt_secret() -> str:
    """Return JWT_SECRET after verifying it is set and at least 32 characters."""
    if not JWT_SECRET or len(JWT_SECRET) < JWT_MIN_SECRET_LENGTH:
        raise ValueError(
            f"JWT_SECRET must be set and at least {JWT_MIN_SECRET_LENGTH} characters long"
        )
    return JWT_SECRET


def require_production_secrets() -> None:
    """
    Fail fast in production if any critical secret is missing, default,
    placeholder (``changeme`` / ``CHANGE_ME``), or too short.
    No-op outside production. Never includes secret values in errors.
    """
    if not is_production():
        return

    invalid: list[str] = []

    if _is_weak_secret(JWT_SECRET) or len(JWT_SECRET) < JWT_MIN_SECRET_LENGTH:
        invalid.append(f"JWT_SECRET (min {JWT_MIN_SECRET_LENGTH} chars, non-default)")

    if _is_weak_secret(INTERNAL_API_KEY) or len(INTERNAL_API_KEY) < INTERNAL_API_KEY_MIN_LENGTH:
        invalid.append(f"INTERNAL_API_KEY (min {INTERNAL_API_KEY_MIN_LENGTH} chars, non-default)")

    for name, value in (
        ("POSTGRES_PASSWORD", POSTGRES_PASSWORD),
        ("MONGO_PASSWORD", MONGO_PASSWORD),
        ("REDIS_PASSWORD", REDIS_PASSWORD),
    ):
        if _is_weak_secret(value):
            invalid.append(name)

    for env_name in (
        "AIRFLOW_DB_PASSWORD",
        "AIRFLOW__API_AUTH__JWT_SECRET",
        "_AIRFLOW_WWW_USER_PASSWORD",
    ):
        raw = os.getenv(env_name)
        if raw is not None and _is_weak_secret(raw):
            invalid.append(env_name)

    if invalid:
        raise ValueError(
            "Refusing to start in production with missing, default, or placeholder secrets: "
            + ", ".join(invalid)
        )


# ---------------------------------------------------------------------------
# Price Alerts & Web Push (B8)
# ---------------------------------------------------------------------------
# VAPID_PRIVATE_KEY is a secret: never log it and never return it from any endpoint.
VAPID_PUBLIC_KEY = os.getenv("VAPID_PUBLIC_KEY", "").strip()
VAPID_PRIVATE_KEY = os.getenv("VAPID_PRIVATE_KEY", "").strip()
VAPID_SUBJECT = os.getenv("VAPID_SUBJECT", "mailto:you@example.com").strip()
ALERT_LIMIT_FREE = int(os.getenv("ALERT_LIMIT_FREE", "3"))
ALERT_LIMIT_PREMIUM = int(os.getenv("ALERT_LIMIT_PREMIUM", "25"))
PUSH_MAX_SUBSCRIPTIONS_PER_USER = int(os.getenv("PUSH_MAX_SUBSCRIPTIONS_PER_USER", "5"))
PUSH_TEST_RATE_LIMIT_PER_HOUR = int(os.getenv("PUSH_TEST_RATE_LIMIT_PER_HOUR", "3"))
