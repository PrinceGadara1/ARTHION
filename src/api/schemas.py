"""
src/api/schemas.py

Shared Pydantic models and custom validated types for ARTHION API endpoints.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

from config.settings import API_STALE_DAYS, NIFTY_50_SECTORS, NIFTY_50_TICKERS

IST = ZoneInfo("Asia/Kolkata")

VALID_SYMBOLS: frozenset[str] = frozenset(
    ticker.strip().upper().removesuffix(".NS") for ticker in NIFTY_50_TICKERS
)


def normalize_symbol(symbol: str) -> str:
    """Trim whitespace, uppercase, and strip a trailing ``.NS`` suffix."""
    return symbol.strip().upper().removesuffix(".NS")


def validate_symbol(symbol: str) -> str:
    """Validate that ``symbol`` belongs to the NIFTY 50 whitelist."""
    cleaned = normalize_symbol(symbol)
    if not cleaned or cleaned not in VALID_SYMBOLS:
        raise ValueError(
            f"Unknown symbol '{cleaned}': must be a valid NIFTY 50 ticker (e.g. RELIANCE, TCS, INFY)."
        )
    return cleaned


SymbolStr = Annotated[str, AfterValidator(validate_symbol)]


class ErrorResponse(BaseModel):
    """Standard error payload returned by all error handlers."""

    error: str
    code: int

    model_config = ConfigDict(
        json_schema_extra={"example": {"error": "Stock XYZZ not found", "code": 404}}
    )


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing, invalid, expired, or revoked credentials"},
    404: {"model": ErrorResponse, "description": "Requested symbol, resource, or task was not found"},
    409: {"model": ErrorResponse, "description": "Resource conflict (e.g. email already registered)"},
    422: {"model": ErrorResponse, "description": "Request path, query, or body validation failed"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After header)"},
}


class ServiceHealth(BaseModel):
    """Health status for an individual backing store."""

    status: Literal["up", "down"]
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response schema for ``GET /api/v1/health``."""

    status: Literal["ok", "degraded"]
    services: dict[str, ServiceHealth]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "services": {
                    "postgres": {"status": "up", "details": {"timescaledb_installed": True}},
                    "mongodb": {"status": "up", "details": {"status": "connected"}},
                    "redis": {"status": "up", "details": {"status": "connected"}},
                },
            }
        }
    )


def coerce_optional_float(val: Any) -> float | None:
    """Convert numeric/Decimal values to float, mapping None/NaN/NaT/Inf to None."""
    if val is None or val is pd.NaT or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    num = float(val)
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def coerce_optional_date(val: Any) -> date | None:
    """Convert date/datetime/Timestamp/ISO string to date, mapping NaT/NaN/None to None."""
    if val is None or val is pd.NaT:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return pd.to_datetime(val).date()


def coerce_optional_datetime(val: Any) -> datetime | None:
    """Convert datetime/Timestamp/ISO string to datetime, mapping NaT/NaN/None to None."""
    if val is None or val is pd.NaT:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, pd.Timestamp):
        return val.to_pydatetime()
    if isinstance(val, datetime):
        return val
    return pd.to_datetime(val).to_pydatetime()


OptionalFloat = Annotated[float | None, BeforeValidator(coerce_optional_float)]
OptionalDate = Annotated[date | None, BeforeValidator(coerce_optional_date)]
OptionalDatetime = Annotated[datetime | None, BeforeValidator(coerce_optional_datetime)]


class StockListItem(BaseModel):
    """Summary row for a single NIFTY 50 symbol in ``GET /api/v1/stocks``."""

    symbol: str
    sector: str | None = None
    close: OptionalFloat = None
    day_change_pct: OptionalFloat = None
    signal: str | None = None
    confidence: OptionalFloat = None
    risk_rating: str | None = None
    as_of: OptionalDate = None
    is_stale: bool | None = None


class StockListResponse(BaseModel):
    """Response payload for ``GET /api/v1/stocks``."""

    count: int
    stocks: list[StockListItem]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "count": 1,
                "stocks": [
                    {
                        "symbol": "RELIANCE",
                        "sector": "Energy",
                        "close": 1258.4,
                        "day_change_pct": 1.15,
                        "signal": "BUY",
                        "confidence": 0.72,
                        "risk_rating": "Medium",
                        "as_of": "2026-12-18",
                        "is_stale": False,
                    }
                ],
            }
        }
    )


class OHLCVInterval(str, Enum):
    """Supported OHLCV bar intervals."""

    DAILY = "daily"


class OHLCVBar(BaseModel):
    """Single daily OHLCV bar in a stock profile."""

    timestamp: datetime
    open: OptionalFloat = None
    high: OptionalFloat = None
    low: OptionalFloat = None
    close: OptionalFloat = None
    volume: OptionalFloat = None
    vwap: OptionalFloat = None


class StockOHLCVResponse(BaseModel):
    """OHLCV history response for ``GET /api/v1/stocks/{symbol}/ohlcv``."""

    symbol: str
    interval: OHLCVInterval
    days: int
    count: int
    bars: list[OHLCVBar]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "RELIANCE",
                "interval": "daily",
                "days": 30,
                "count": 1,
                "bars": [
                    {
                        "timestamp": "2026-12-18T10:00:00Z",
                        "open": 1245.0,
                        "high": 1262.5,
                        "low": 1240.0,
                        "close": 1258.4,
                        "volume": 6543210.0,
                        "vwap": 1253.2,
                    }
                ],
            }
        }
    )


class FundamentalsSummary(BaseModel):
    """Latest fundamental valuation metrics and 52-week price range for a stock."""

    pe_ratio: OptionalFloat = None
    pb_ratio: OptionalFloat = None
    market_cap: OptionalFloat = None
    roe: OptionalFloat = None
    debt_equity: OptionalFloat = None
    revenue_growth: OptionalFloat = None
    week52_high: OptionalFloat = None
    week52_low: OptionalFloat = None
    week52_position: OptionalFloat = None
    updated_at: OptionalDatetime = None


class TechnicalsSummary(BaseModel):
    """Latest technical indicator snapshot for a stock."""

    timestamp: OptionalDatetime = None
    sma_20: OptionalFloat = None
    sma_50: OptionalFloat = None
    sma_200: OptionalFloat = None
    rsi_14: OptionalFloat = None
    macd: OptionalFloat = None
    macd_signal: OptionalFloat = None
    macd_hist: OptionalFloat = None
    bb_upper: OptionalFloat = None
    bb_middle: OptionalFloat = None
    bb_lower: OptionalFloat = None


class StockAnalysisSummary(BaseModel):
    """Latest validated LLM analysis (returned only when ``status == 'ok'``)."""

    trade_date: date
    prompt_version: str
    model: str | None = None
    status: str
    stance: str | None = None
    confidence_pct: OptionalFloat = None
    macro_context: str | None = None
    company_developments: str | None = None
    risk_adjusted_view: str | None = None
    key_risks: list[Any] = Field(default_factory=list)
    cited_articles: dict[str, Any] | list[Any] = Field(default_factory=list)
    disclaimer: str | None = None
    created_at: OptionalDatetime = None


def clean_str(val: Any) -> str | None:
    """Return stripped non-empty string or None for None/NaN/NaT/blank."""
    if val is None or val is pd.NaT:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    return text if text else None


def compute_is_stale(as_of: date | None, reference_date: date | None = None) -> bool | None:
    """Return True if ``as_of`` is older than ``API_STALE_DAYS`` vs ``reference_date`` (IST)."""
    if as_of is None:
        return None
    ref = reference_date or datetime.now(IST).date()
    return (ref - as_of).days > API_STALE_DAYS


class StockProfileResponse(BaseModel):
    """Full stock profile payload for ``GET /api/v1/stocks/{symbol}``."""

    symbol: str
    sector: str | None = None
    ohlcv: list[OHLCVBar]
    fundamentals: FundamentalsSummary | None = None
    technicals: TechnicalsSummary | None = None
    analysis: StockAnalysisSummary | None = None
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "RELIANCE",
                "sector": "Energy",
                "ohlcv": [],
                "fundamentals": {
                    "pe_ratio": 25.4,
                    "pb_ratio": 2.1,
                    "revenue_growth": 0.12,
                    "week52_high": 1608.0,
                    "week52_low": 1156.0,
                    "week52_position": 0.62,
                },
                "technicals": {"rsi_14": 58.2, "sma_20": 1240.0},
                "analysis": None,
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class SimilarStockItem(BaseModel):
    """Single peer stock ranked by 1-year daily-return correlation plus sector bonus."""

    symbol: str
    sector: str | None = None
    correlation: float
    close: OptionalFloat = None
    day_change_pct: OptionalFloat = None
    signal: str | None = None


class SimilarStocksResponse(BaseModel):
    """Response payload for ``GET /api/v1/stocks/{symbol}/similar``."""

    symbol: str
    count: int
    similar: list[SimilarStockItem]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "TCS",
                "count": 1,
                "similar": [
                    {
                        "symbol": "INFY",
                        "sector": "IT",
                        "correlation": 0.78,
                        "close": 1820.0,
                        "day_change_pct": -1.25,
                        "signal": "HOLD",
                    }
                ],
            }
        }
    )


class StockSignalResponse(BaseModel):
    """Latest pre-computed trading signal payload for ``GET /api/v1/stocks/{symbol}/signal``."""

    symbol: str
    trade_date: date
    horizon_days: int
    signal: str
    confidence: OptionalFloat = None
    p_buy: OptionalFloat = None
    p_hold: OptionalFloat = None
    p_sell: OptionalFloat = None
    risk_score: OptionalFloat = None
    risk_rating: str | None = None
    drivers: Any = None
    explanation: str | None = None
    model_version: str | None = None
    is_stale: bool
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "TCS",
                "trade_date": "2026-12-18",
                "horizon_days": 5,
                "signal": "BUY",
                "confidence": 0.74,
                "p_buy": 0.74,
                "p_hold": 0.18,
                "p_sell": 0.08,
                "risk_score": 38.5,
                "risk_rating": "Medium",
                "drivers": [{"feature": "rsi_14", "shap": 0.14}],
                "explanation": "Momentum and FII inflows support a positive 5-day outlook.",
                "model_version": "v20261218",
                "is_stale": False,
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class NewsSentiment(BaseModel):
    """Extracted VADER/FinBERT sentiment fields, or null when article is unscored."""

    finbert_score: OptionalFloat = None
    finbert_label: str | None = None
    vader_compound: OptionalFloat = None


class NewsArticleItem(BaseModel):
    """Normalized news article returned by ``GET /api/v1/stocks/{symbol}/news``."""

    headline: str | None = None
    summary: str | None = None
    source: str | None = None
    url: str | None = None
    published_at: OptionalDatetime = None
    tickers: list[str] = Field(default_factory=list)
    sentiment: NewsSentiment | None = None


class StockNewsResponse(BaseModel):
    """Response payload for ``GET /api/v1/stocks/{symbol}/news``."""

    symbol: str
    count: int
    articles: list[NewsArticleItem]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "symbol": "TCS",
                "count": 1,
                "articles": [
                    {
                        "headline": "TCS wins multi-year cloud transformation deal",
                        "summary": "Large European banking mandate announced.",
                        "source": "Livemint",
                        "url": "https://example.com/tcs-deal",
                        "published_at": "2026-12-18T09:30:00Z",
                        "tickers": ["TCS"],
                        "sentiment": {
                            "finbert_score": 0.82,
                            "finbert_label": "positive",
                            "vader_compound": 0.45,
                        },
                    }
                ],
            }
        }
    )


class ProbInterval(BaseModel):
    """
    Ensemble spread band ``[clip(prob_up - prob_std, 0, 1), clip(prob_up + prob_std, 0, 1)]``.

    What it IS: a ``+/- 1 * prob_std`` spread around the calibrated ``prob_up`` using
    the cross-seed standard deviation across the XGBoost seed ensemble, indicating
    model seed-disagreement (epistemic variance).
    What it is NOT: a calibrated frequentist confidence interval, Bayesian credible
    interval, or return-magnitude prediction interval (``prob_std`` is computed on
    raw ensemble probabilities before Platt sigmoid calibration).
    """

    low: float
    high: float


class NiftyPredictionResponse(BaseModel):
    """Latest NIFTY 50 next-day prediction for ``GET /api/v1/nifty/prediction``."""

    trade_date: date
    direction: str
    prob_up: float
    confidence: OptionalFloat = None
    interval: ProbInterval | None = Field(
        default=None,
        description=(
            "Cross-seed XGBoost ensemble spread [clip(prob_up - prob_std, 0, 1), "
            "clip(prob_up + prob_std, 0, 1)]. Reflects +/-1 std of raw ensemble seed "
            "disagreement; it is NOT a calibrated statistical confidence interval or "
            "return-magnitude prediction interval."
        ),
    )
    drivers: Any = None
    narrative: dict[str, Any] | None = None
    model_version: str | None = None
    is_stale: bool
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "trade_date": "2026-12-18",
                "direction": "UP",
                "prob_up": 0.64,
                "confidence": 0.64,
                "interval": {"low": 0.58, "high": 0.70},
                "drivers": [{"feature": "spx_ret_1d", "shap": 0.19}],
                "narrative": None,
                "model_version": "xgb_v1",
                "is_stale": False,
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class MacroSeriesPoint(BaseModel):
    """Single daily close observation in a macro factor sparkline series."""

    date: date
    value: float


class MacroFactorCard(BaseModel):
    """Snapshot and 30-session history for a single macro factor card."""

    key: str = Field(description="Macro series key (SPX, INDIAVIX, USDINR, BRENT).")
    label: str = Field(description="Human-readable display label.")
    unit: str = Field(description="Measurement unit (pts, %, INR, USD/bbl).")
    latest: float
    prev: OptionalFloat = None
    change: OptionalFloat = None
    change_pct: OptionalFloat = Field(
        default=None,
        description="1-session percentage change ((latest - prev) / prev * 100).",
    )
    as_of: date
    series: list[MacroSeriesPoint] = Field(
        default_factory=list,
        description="Up to the last 30 valid trading sessions ordered ascending by date.",
    )


class FiiDiiFlowPoint(BaseModel):
    """Single session institutional net flow from ``fii_dii_flows``."""

    trade_date: date
    fii_net: OptionalFloat = Field(
        default=None,
        description="FII net cash-market flow in INR crore (as stored in fii_dii_flows).",
    )
    dii_net: OptionalFloat = Field(
        default=None,
        description="DII net cash-market flow in INR crore (as stored in fii_dii_flows).",
    )


class FlowsSummary(BaseModel):
    """5-session rolling sum of institutional net flows in INR crore."""

    fii_net_5d: OptionalFloat = Field(
        default=None,
        description="Sum of fii_net over the last 5 available sessions (INR crore).",
    )
    dii_net_5d: OptionalFloat = Field(
        default=None,
        description="Sum of dii_net over the last 5 available sessions (INR crore).",
    )


class NiftyMacroResponse(BaseModel):
    """Macro factor cards and FII/DII flows for ``GET /api/v1/nifty/macro``.

    Series values come directly from ``macro_daily``; missing series or null
    closes are omitted rather than defaulted to zero. Flow values are returned
    as stored in ``fii_dii_flows`` (INR crore).
    """

    as_of: date | None = None
    cards: list[MacroFactorCard] = Field(default_factory=list)
    flows: list[FiiDiiFlowPoint] = Field(
        default_factory=list,
        description="Up to the last 10 sessions ordered ascending by trade_date (INR crore).",
    )
    flows_summary: FlowsSummary = Field(default_factory=FlowsSummary)
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "as_of": "2026-12-18",
                "cards": [
                    {
                        "key": "SPX",
                        "label": "S&P 500",
                        "unit": "pts",
                        "latest": 7196.6,
                        "prev": 7150.25,
                        "change": 46.35,
                        "change_pct": 0.6482,
                        "as_of": "2026-12-17",
                        "series": [
                            {"date": "2026-12-16", "value": 7150.25},
                            {"date": "2026-12-17", "value": 7196.6},
                        ],
                    },
                    {
                        "key": "INDIAVIX",
                        "label": "India VIX",
                        "unit": "%",
                        "latest": 13.64,
                        "prev": 14.1,
                        "change": -0.46,
                        "change_pct": -3.2624,
                        "as_of": "2026-12-18",
                        "series": [
                            {"date": "2026-12-17", "value": 14.1},
                            {"date": "2026-12-18", "value": 13.64},
                        ],
                    },
                    {
                        "key": "USDINR",
                        "label": "USD/INR",
                        "unit": "INR",
                        "latest": 92.385,
                        "prev": 92.21,
                        "change": 0.175,
                        "change_pct": 0.1898,
                        "as_of": "2026-12-18",
                        "series": [
                            {"date": "2026-12-17", "value": 92.21},
                            {"date": "2026-12-18", "value": 92.385},
                        ],
                    },
                    {
                        "key": "BRENT",
                        "label": "Brent crude",
                        "unit": "USD/bbl",
                        "latest": 87.38,
                        "prev": 86.12,
                        "change": 1.26,
                        "change_pct": 1.4631,
                        "as_of": "2026-12-18",
                        "series": [
                            {"date": "2026-12-17", "value": 86.12},
                            {"date": "2026-12-18", "value": 87.38},
                        ],
                    },
                ],
                "flows": [
                    {
                        "trade_date": "2026-12-07",
                        "fii_net": 683.64,
                        "dii_net": 3344.6,
                    },
                    {
                        "trade_date": "2026-12-08",
                        "fii_net": -10230.39,
                        "dii_net": 14879.4,
                    },
                ],
                "flows_summary": {
                    "fii_net_5d": -9810.74,
                    "dii_net_5d": 21253.25,
                },
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class SignalLevel(str, Enum):
    """Ordered trading signal levels (SELL < HOLD < BUY)."""

    SELL = "SELL"
    HOLD = "HOLD"
    BUY = "BUY"

    @classmethod
    def _missing_(cls, value: object) -> SignalLevel | None:
        if isinstance(value, str):
            upper = value.strip().upper()
            for member in cls:
                if member.value == upper:
                    return member
        return None

    @property
    def rank(self) -> int:
        return list(SignalLevel).index(self)


class RiskLevel(str, Enum):
    """Ordered risk rating levels (Low < Medium < High)."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"

    @classmethod
    def _missing_(cls, value: object) -> RiskLevel | None:
        if isinstance(value, str):
            lower = value.strip().lower()
            for member in cls:
                if member.value.lower() == lower:
                    return member
        return None

    @property
    def rank(self) -> int:
        return list(RiskLevel).index(self)


VALID_SECTORS: dict[str, str] = {
    sector.lower(): sector for sector in sorted(set(NIFTY_50_SECTORS.values()))
}


def empty_str_to_none(val: Any) -> Any:
    """Coerce empty query string values (e.g. ``?min_confidence=``) to None."""
    if isinstance(val, str) and not val.strip():
        return None
    return val


def validate_sector(value: str | None) -> str | None:
    """Case-insensitively validate sector against ``NIFTY_50_SECTORS``."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    canonical = VALID_SECTORS.get(cleaned.lower())
    if canonical is None:
        valid_list = ", ".join(VALID_SECTORS.values())
        raise ValueError(f"Unknown sector '{cleaned}'. Valid sectors: {valid_list}")
    return canonical


SectorStr = Annotated[str | None, BeforeValidator(empty_str_to_none), AfterValidator(validate_sector)]


class ScreenerFilters(BaseModel):
    """Normalized filters applied to a screener query."""

    min_signal: SignalLevel | None = None
    max_risk: RiskLevel | None = None
    sector: str | None = None
    min_confidence: float | None = None
    limit: int | None = None


class ScreenerResponse(BaseModel):
    """Response payload for ``GET /api/v1/screener``."""

    filters: ScreenerFilters
    count: int
    stocks: list[StockListItem]
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "filters": {
                    "min_signal": "BUY",
                    "max_risk": "Medium",
                    "sector": "IT",
                    "min_confidence": None,
                    "limit": None,
                },
                "count": 1,
                "stocks": [],
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


SentimentTrend = Literal["improving", "deteriorating", "flat"]


class ScreenerUniverseItem(BaseModel):
    """Single NIFTY 50 row in ``GET /api/v1/screener/universe``."""

    symbol: str
    sector: str | None = None
    close: OptionalFloat = None
    day_change_pct: OptionalFloat = None
    market_cap: OptionalFloat = None
    pe_ratio: OptionalFloat = None
    signal: str | None = None
    confidence: OptionalFloat = None
    risk_rating: str | None = None
    sentiment_score_7d: OptionalFloat = None
    sentiment_trend: SentimentTrend | None = None
    n_articles_7d: int | None = None


class ScreenerUniverseResponse(BaseModel):
    """Response payload for ``GET /api/v1/screener/universe``."""

    as_of: OptionalDate = None
    count: int
    stocks: list[ScreenerUniverseItem]
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "as_of": "2026-12-18",
                "count": 1,
                "stocks": [
                    {
                        "symbol": "RELIANCE",
                        "sector": "Energy",
                        "close": 1258.4,
                        "day_change_pct": 1.15,
                        "market_cap": 16861543530496.0,
                        "pe_ratio": 20.5,
                        "signal": "BUY",
                        "confidence": 0.72,
                        "risk_rating": "Medium",
                        "sentiment_score_7d": 0.28,
                        "sentiment_trend": "improving",
                        "n_articles_7d": 6,
                    }
                ],
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class MarketBreadth(BaseModel):
    """Daily advance/decline counts across NIFTY 50 stocks with valid 1-day returns."""

    advancers: int
    decliners: int
    unchanged: int


class MarketMover(BaseModel):
    """Single top gainer or loser row in ``GET /api/v1/market/overview``."""

    symbol: str
    sector: str | None = None
    close: OptionalFloat = None
    day_change_pct: float


class SectorPerformance(BaseModel):
    """Aggregated daily performance and breadth for a single sector."""

    sector: str
    change_pct: float
    advancers: int
    decliners: int
    count: int
    weighting: Literal["market_cap", "equal"]


class MarketIndexQuote(BaseModel):
    """Benchmark index daily quote computed from the last two daily closes."""

    symbol: str
    name: str
    price: float
    prev_close: float
    change: float
    change_pct: float
    ts: str | None = None
    source: Literal["daily"] = "daily"


class MarketOverviewResponse(BaseModel):
    """Response payload for ``GET /api/v1/market/overview``."""

    as_of: OptionalDate = None
    is_stale: bool | None = None
    breadth: MarketBreadth
    gainers: list[MarketMover]
    losers: list[MarketMover]
    sectors: list[SectorPerformance]
    indices: list[MarketIndexQuote]
    disclaimer: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "as_of": "2026-12-18",
                "is_stale": False,
                "breadth": {"advancers": 28, "decliners": 19, "unchanged": 2},
                "gainers": [
                    {
                        "symbol": "TCS",
                        "sector": "IT",
                        "close": 4120.5,
                        "day_change_pct": 2.45,
                    }
                ],
                "losers": [
                    {
                        "symbol": "INFY",
                        "sector": "IT",
                        "close": 1820.0,
                        "day_change_pct": -1.85,
                    }
                ],
                "sectors": [
                    {
                        "sector": "IT",
                        "change_pct": 0.92,
                        "advancers": 4,
                        "decliners": 2,
                        "count": 6,
                        "weighting": "market_cap",
                    }
                ],
                "indices": [
                    {
                        "symbol": "NIFTY50",
                        "name": "NIFTY 50",
                        "price": 24500.25,
                        "prev_close": 24380.1,
                        "change": 120.15,
                        "change_pct": 0.49,
                        "ts": "2026-12-18T00:00:00+05:30",
                        "source": "daily",
                    }
                ],
                "disclaimer": "This is not investment advice. AI predictions are probabilistic.",
            }
        }
    )


class AnalysisGenerateRequest(BaseModel):
    """Request body for ``POST /api/v1/analysis/generate``."""

    symbol: SymbolStr

    model_config = ConfigDict(json_schema_extra={"example": {"symbol": "INFY"}})


class AnalysisGenerateResponse(BaseModel):
    """Accepted response for ``POST /api/v1/analysis/generate``."""

    task_id: str
    status: Literal["queued", "running"] = "queued"

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "48eb1489-f4d6-43a5-bdc8-6dadd96a3c75",
                "status": "queued",
            }
        }
    )


class AnalysisTaskStatusResponse(BaseModel):
    """Task status and result payload for ``GET /api/v1/analysis/status/{task_id}``."""

    task_id: str
    symbol: str
    status: Literal["queued", "running", "done", "failed"]
    result: StockAnalysisSummary | None = None
    error: str | None = None
    created_at: OptionalDatetime = None
    updated_at: OptionalDatetime = None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "48eb1489-f4d6-43a5-bdc8-6dadd96a3c75",
                "symbol": "INFY",
                "status": "done",
                "result": None,
                "error": None,
                "created_at": "2026-12-18T20:52:09Z",
                "updated_at": "2026-12-18T20:52:16Z",
            }
        }
    )


def analysis_df_to_summary(df: pd.DataFrame | None) -> StockAnalysisSummary | None:
    """Convert the top ``stock_analysis`` row to ``StockAnalysisSummary`` only if ``status == 'ok'``."""
    if df is None or df.empty:
        return None
    row = df.iloc[0].to_dict()
    if (clean_str(row.get("status")) or "").lower() != "ok":
        return None
    t_date = coerce_optional_date(row.get("trade_date"))
    p_ver = clean_str(row.get("prompt_version"))
    if t_date is None or p_ver is None:
        return None
    key_risks = row.get("key_risks")
    cited = row.get("cited_articles")
    return StockAnalysisSummary(
        trade_date=t_date,
        prompt_version=p_ver,
        model=clean_str(row.get("model")),
        status="ok",
        stance=clean_str(row.get("stance")),
        confidence_pct=coerce_optional_float(row.get("confidence_pct")),
        macro_context=clean_str(row.get("macro_context")),
        company_developments=clean_str(row.get("company_developments")),
        risk_adjusted_view=clean_str(row.get("risk_adjusted_view")),
        key_risks=key_risks if isinstance(key_risks, list) else [],
        cited_articles=cited if isinstance(cited, (dict, list)) else [],
        disclaimer=clean_str(row.get("disclaimer")),
        created_at=coerce_optional_datetime(row.get("created_at")),
    )


class WatchlistItem(BaseModel):
    """Saved watchlist entry returned by ``GET /api/v1/watchlist``."""

    symbol: str
    added_at: OptionalDatetime = None


class WatchlistResponse(BaseModel):
    """Response payload for ``GET /api/v1/watchlist``."""

    count: int
    items: list[WatchlistItem]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "count": 1,
                "items": [
                    {
                        "symbol": "TCS",
                        "added_at": "2026-12-21T16:00:00Z",
                    }
                ],
            }
        }
    )


class WatchlistItemResponse(BaseModel):
    """Response payload for idempotent ``PUT /api/v1/watchlist/{symbol}``."""

    symbol: str
    added: bool

    model_config = ConfigDict(
        json_schema_extra={"example": {"symbol": "TCS", "added": True}}
    )


class WatchlistQuoteItem(BaseModel):
    """Watchlist entry joined with latest quote, signal, confidence, and risk."""

    symbol: str
    added_at: OptionalDatetime = None
    sector: str | None = None
    close: OptionalFloat = None
    day_change_pct: OptionalFloat = None
    signal: str | None = None
    confidence: OptionalFloat = None
    risk_rating: str | None = None
    as_of: OptionalDate = None
    is_stale: bool | None = None


class WatchlistQuotesResponse(BaseModel):
    """Response payload for ``GET /api/v1/watchlist/quotes``."""

    count: int
    items: list[WatchlistQuoteItem]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "count": 1,
                "items": [
                    {
                        "symbol": "TCS",
                        "added_at": "2026-12-21T16:00:00Z",
                        "sector": "IT",
                        "close": 4120.5,
                        "day_change_pct": 1.25,
                        "signal": "BUY",
                        "confidence": 0.72,
                        "risk_rating": "Medium",
                        "as_of": "2026-12-21",
                        "is_stale": False,
                    }
                ],
            }
        }
    )


AlertDirection = Literal["above", "below"]
AlertStatus = Literal["active", "triggered", "cancelled"]


def validate_https_endpoint(value: str) -> str:
    """Validate that a Web Push endpoint is a well-formed ``https://`` URL with a host."""
    cleaned = value.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Push endpoint must be a valid https URL")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc or not parsed.hostname:
        raise ValueError("Push endpoint must be an https URL with a valid host")
    return cleaned


HttpsEndpointStr = Annotated[
    str,
    Field(min_length=1, max_length=2048),
    AfterValidator(validate_https_endpoint),
]


class AlertCreateRequest(BaseModel):
    """Request body for ``POST /api/v1/alerts``."""

    symbol: str
    direction: AlertDirection
    target_price: float = Field(gt=0)


class AlertUpdateRequest(BaseModel):
    """Request body for ``PATCH /api/v1/alerts/{id}`` (cancel or re-arm)."""

    status: Literal["active", "cancelled"]


class AlertItem(BaseModel):
    """Price alert record returned by ``/api/v1/alerts`` endpoints."""

    id: int
    symbol: str
    direction: AlertDirection
    target_price: float
    status: AlertStatus
    created_at: OptionalDatetime = None
    triggered_at: OptionalDatetime = None
    triggered_price: OptionalFloat = None


class AlertsListResponse(BaseModel):
    """Response payload for ``GET /api/v1/alerts``."""

    count: int
    active_count: int
    limit: int
    items: list[AlertItem]


class PushSubscriptionKeys(BaseModel):
    """Client encryption keys from ``PushSubscription.toJSON().keys``."""

    p256dh: str = Field(min_length=1, max_length=512)
    auth: str = Field(min_length=1, max_length=512)


class PushSubscribeRequest(BaseModel):
    """Request body for ``POST /api/v1/push/subscribe``."""

    endpoint: HttpsEndpointStr
    keys: PushSubscriptionKeys


class PushDeleteRequest(BaseModel):
    """Request body for ``DELETE /api/v1/push/subscribe``."""

    endpoint: HttpsEndpointStr


class PushSubscriptionItem(BaseModel):
    """Public metadata for a stored push subscription (never returns keys)."""

    id: int
    endpoint: str
    user_agent: str | None = None
    created_at: OptionalDatetime = None
    last_success_at: OptionalDatetime = None


class PushPublicKeyResponse(BaseModel):
    """Response payload for ``GET /api/v1/push/public-key``."""

    public_key: str


class PushTestResponse(BaseModel):
    """Summary returned by ``POST /api/v1/push/test``."""

    sent: int
    failed: int
    removed: int
