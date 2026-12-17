"""
src/rag/context_builder.py

Assemble the complete, look-ahead-free, budget-bounded context for one stock on
one day `ds` before sending anything to the LLM (Step 2.4-S5).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import hashlib
import json
import re
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd
from sqlalchemy import text

from config.settings import (
    COMPANY_NAME_TO_TICKER,
    LLM_CONTEXT_MAX_CHARS,
    NIFTY_50_SECTORS,
    PROMPT_VERSION,
    RAG_LOOKBACK_DAYS,
    RAG_TOP_K,
)
from src.database.data_store import DataStore
from src.rag.retriever import Hit, search_news, validate_tickers
from src.utils.logger import get_logger

logger = get_logger(__name__)

_STALE_TRADING_DAYS = 3
_DATE_TOKEN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CITATION_TAG_RE = re.compile(r"\[A\d+\]")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{3})*(?:\.\d+)?")

_DOMAIN_SOURCE_MAP = {
    "economictimes.indiatimes.com": "ET Markets",
    "www.moneycontrol.com": "Moneycontrol",
    "moneycontrol.com": "Moneycontrol",
    "www.business-standard.com": "Business Standard",
    "business-standard.com": "Business Standard",
}


def _build_symbol_to_company() -> dict[str, str]:
    """Derive a clean display company name for each symbol from settings."""
    best: dict[str, str] = {}
    for name, sym in COMPANY_NAME_TO_TICKER.items():
        if sym not in best or len(name) > len(best[sym]):
            best[sym] = name
    acronyms = {"tcs", "itc", "sbi", "hdfc", "icici", "ntpc", "ongc", "bpcl", "hcltech", "tmpv", "l&t"}
    display: dict[str, str] = {}
    for sym, raw_name in best.items():
        words = []
        for w in raw_name.split():
            if w.lower() in acronyms:
                words.append(w.upper())
            else:
                words.append(w.capitalize())
        display[sym] = " ".join(words)
    return display


_SYMBOL_TO_COMPANY = _build_symbol_to_company()


@dataclass
class AnalysisContext:
    """All grounded facts an LLM is allowed to cite for one stock on day `ds`."""

    symbol: str
    company_name: str
    sector: str
    ds: str
    articles: list[Hit] = field(default_factory=list)
    fundamentals: dict[str, Any] | None = None
    signal: dict[str, Any] | None = None
    price_pred: dict[str, Any] | None = None
    sentiment: float | None = None
    missing: list[str] = field(default_factory=list)

    def cited_articles(self) -> list[tuple[str, Hit]]:
        """Return articles paired with short citation ids [A1]..[An]."""
        return [(f"A{idx}", hit) for idx, hit in enumerate(self.articles, start=1)]


def _to_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return pd.to_datetime(val).date()
        except Exception:
            return None
    try:
        if pd.isna(val):
            return None
        return pd.to_datetime(val).date()
    except Exception:
        return None


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if pd.notna(f) else None


def _trading_days_old(older: date, newer: date) -> int:
    """Count weekday trading days strictly after `older` up to and including `newer`."""
    if older >= newer:
        return 0
    count = 0
    cur = older + timedelta(days=1)
    while cur <= newer:
        if cur.weekday() < 5:
            count += 1
        cur += timedelta(days=1)
    return count


def _fetch_fundamentals(store: Any, symbol: str) -> dict[str, Any] | None:
    """Fetch latest fundamentals snapshot for `symbol` (labeled point_in_time=False)."""
    row: dict[str, Any] | None = None
    if hasattr(store, "get_fundamentals"):
        raw = store.get_fundamentals(symbol)
        if isinstance(raw, pd.DataFrame):
            if not raw.empty:
                row = raw.iloc[0].to_dict()
        elif isinstance(raw, dict):
            row = raw
    elif hasattr(store, "_engine") and getattr(store, "_engine", None) is not None:
        stmt = text(
            """
            SELECT symbol, pe_ratio, pb_ratio, market_cap, roe, debt_equity, updated_at
            FROM fundamentals
            WHERE symbol = :symbol
            LIMIT 1
            """
        )
        with store._engine.connect() as conn:
            rec = conn.execute(stmt, {"symbol": symbol}).mappings().first()
            if rec is not None:
                row = dict(rec)

    if not row:
        return None

    updated = _to_date(row.get("updated_at"))
    return {
        "pe_ratio": _to_float(row.get("pe_ratio")),
        "pb_ratio": _to_float(row.get("pb_ratio")),
        "roe": _to_float(row.get("roe")),
        "debt_equity": _to_float(row.get("debt_equity")),
        "market_cap": _to_float(row.get("market_cap")),
        "updated_at": updated.isoformat() if updated else None,
        "point_in_time": False,
    }


def _fetch_signal(store: Any, symbol: str, ds_date: date) -> dict[str, Any] | None:
    """Fetch latest trading_signals row on or before `ds_date` if within 3 trading days."""
    df: pd.DataFrame | None = None
    if hasattr(store, "_engine") and getattr(store, "_engine", None) is not None:
        stmt = text(
            """
            SELECT symbol, trade_date, horizon_days, signal, confidence,
                   p_sell, p_hold, p_buy, risk_score, risk_rating,
                   explanation, model_version
            FROM trading_signals
            WHERE symbol = :symbol AND trade_date <= :ds
            ORDER BY trade_date DESC, horizon_days ASC
            LIMIT 1
            """
        )
        with store._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params={"symbol": symbol, "ds": ds_date})
    elif hasattr(store, "get_latest_signals"):
        raw_df = store.get_latest_signals(symbol)
        if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
            df = raw_df.copy()
            df["_td"] = df["trade_date"].map(_to_date)
            df = df[df["_td"].notna() & (df["_td"] <= ds_date)].sort_values("_td", ascending=False)

    if df is None or df.empty:
        return None

    row = df.iloc[0].to_dict()
    td = _to_date(row.get("trade_date"))
    if td is None or _trading_days_old(td, ds_date) > _STALE_TRADING_DAYS:
        return None

    return {
        "signal": str(row.get("signal") or "").strip().upper(),
        "confidence": _to_float(row.get("confidence")),
        "p_sell": _to_float(row.get("p_sell")),
        "p_hold": _to_float(row.get("p_hold")),
        "p_buy": _to_float(row.get("p_buy")),
        "risk_score": _to_float(row.get("risk_score")),
        "risk_rating": str(row.get("risk_rating") or "Unknown"),
        "explanation": str(row.get("explanation") or "").strip(),
        "model_version": str(row.get("model_version") or "").strip(),
        "trade_date": td.isoformat(),
    }


def _fetch_price_prediction(store: Any, symbol: str, ds_date: date) -> dict[str, Any] | None:
    """Fetch latest price_predictions (xgboost / lstm) <= ds_date within 3 trading days."""
    df: pd.DataFrame | None = None
    if hasattr(store, "_engine") and getattr(store, "_engine", None) is not None:
        stmt = text(
            """
            SELECT DISTINCT ON (model_name)
                symbol, trade_date, model_name, horizon_days, prob_up, pred_return, model_version
            FROM price_predictions
            WHERE symbol = :symbol AND trade_date <= :ds
            ORDER BY model_name, trade_date DESC, horizon_days ASC
            """
        )
        with store._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params={"symbol": symbol, "ds": ds_date})
    elif hasattr(store, "get_latest_predictions"):
        raw_df = store.get_latest_predictions(symbol=symbol)
        if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
            df = raw_df.copy()
            df["_td"] = df["trade_date"].map(_to_date)
            df = df[df["_td"].notna() & (df["_td"] <= ds_date)].sort_values("_td", ascending=False)
            if "model_name" in df.columns:
                df = df.drop_duplicates(subset=["model_name"], keep="first")

    if df is None or df.empty:
        return None

    fresh_models: list[dict[str, Any]] = []
    latest_date: date | None = None
    for rec in df.to_dict(orient="records"):
        td = _to_date(rec.get("trade_date"))
        if td is None or _trading_days_old(td, ds_date) > _STALE_TRADING_DAYS:
            continue
        if latest_date is None or td > latest_date:
            latest_date = td
        fresh_models.append(
            {
                "model_name": str(rec.get("model_name") or "").strip(),
                "prob_up": _to_float(rec.get("prob_up")),
                "pred_return": _to_float(rec.get("pred_return")),
                "horizon_days": int(rec["horizon_days"]) if rec.get("horizon_days") is not None else 1,
                "model_version": str(rec.get("model_version") or "").strip(),
                "trade_date": td.isoformat(),
            }
        )

    if not fresh_models or latest_date is None:
        return None

    return {
        "trade_date": latest_date.isoformat(),
        "models": fresh_models,
    }


def _fetch_sentiment_3d_mean(store: Any, symbol: str, ds_date: date) -> float | None:
    """Compute mean FinBERT score over recent daily_sentiment rows <= ds_date (within 3 trading days)."""
    if not hasattr(store, "get_daily_sentiment"):
        return None
    start_date = ds_date - timedelta(days=7)
    df = store.get_daily_sentiment(symbol, start=start_date, end=ds_date)
    if df is None or df.empty:
        return None

    work = df.copy()
    work["_td"] = work["trade_date"].map(_to_date)
    work = work[work["_td"].notna() & (work["_td"] <= ds_date)].sort_values("_td", ascending=False)
    if work.empty:
        return None

    latest_td = work.iloc[0]["_td"]
    if _trading_days_old(latest_td, ds_date) > _STALE_TRADING_DAYS:
        return None

    scores = [_to_float(v) for v in work.head(3)["finbert_score"].tolist()]
    valid = [s for s in scores if s is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 6)


def build_context(
    symbol: str,
    ds: str,
    store: Any | None = None,
    retriever: Callable[..., list[Hit]] = search_news,
) -> AnalysisContext:
    """
    Assemble grounded context for `symbol` as-of `ds` (YYYY-MM-DD, 15:30 IST).
    Sections older than 3 trading days are treated as missing.
    """
    clean_symbol = validate_tickers([symbol])[0]
    try:
        ds_date = datetime.strptime(ds.strip(), "%Y-%m-%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid ds={ds!r}; expected YYYY-MM-DD") from exc

    company_name = _SYMBOL_TO_COMPANY.get(clean_symbol, clean_symbol)
    sector = NIFTY_50_SECTORS.get(clean_symbol, "Unknown")
    query = f"{company_name} {clean_symbol} recent developments results guidance"

    articles = retriever(
        query,
        as_of=ds_date.isoformat(),
        tickers=[clean_symbol],
        days=RAG_LOOKBACK_DAYS,
        k=RAG_TOP_K,
    )

    own_store = store is None
    active_store = store if store is not None else DataStore()
    try:
        fundamentals = _fetch_fundamentals(active_store, clean_symbol)
        signal = _fetch_signal(active_store, clean_symbol, ds_date)
        price_pred = _fetch_price_prediction(active_store, clean_symbol, ds_date)
        sentiment = _fetch_sentiment_3d_mean(active_store, clean_symbol, ds_date)
    finally:
        if own_store and hasattr(active_store, "close"):
            active_store.close()

    missing: list[str] = []
    if fundamentals is None:
        missing.append("fundamentals")
    if signal is None:
        missing.append("signal")
    if price_pred is None:
        missing.append("price_pred")
    if sentiment is None:
        missing.append("sentiment")
    if not articles:
        missing.append("articles")

    ctx = AnalysisContext(
        symbol=clean_symbol,
        company_name=company_name,
        sector=sector,
        ds=ds_date.isoformat(),
        articles=list(articles),
        fundamentals=fundamentals,
        signal=signal,
        price_pred=price_pred,
        sentiment=sentiment,
        missing=missing,
    )
    logger.info(
        "build_context(%s, %s): articles=%d missing=%s",
        clean_symbol,
        ctx.ds,
        len(ctx.articles),
        ctx.missing,
    )
    return ctx


def _source_from_url(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if host in _DOMAIN_SOURCE_MAP:
        return _DOMAIN_SOURCE_MAP[host]
    return host or "News"


def _format_fundamentals(fund: dict[str, Any] | None) -> str:
    if not fund:
        return "Fundamentals: not available"
    parts: list[str] = []
    if fund.get("pe_ratio") is not None:
        parts.append(f"P/E={fund['pe_ratio']:.2f}")
    if fund.get("pb_ratio") is not None:
        parts.append(f"P/B={fund['pb_ratio']:.2f}")
    if fund.get("roe") is not None:
        parts.append(f"ROE={fund['roe'] * 100:.2f}%")
    if fund.get("debt_equity") is not None:
        parts.append(f"D/E={fund['debt_equity']:.2f}")
    if fund.get("market_cap") is not None:
        mcap_cr = fund["market_cap"] / 1e7
        parts.append(f"MarketCap=Rs {mcap_cr:,.0f} Cr")
    upd = fund.get("updated_at") or "unknown"
    body = ", ".join(parts) if parts else "not available"
    return f"Fundamentals (latest snapshot, point_in_time=False, updated {upd}): {body}"


def _format_signal(sig: dict[str, Any] | None) -> str:
    if not sig:
        return "Signal: not available"
    conf = f"{sig['confidence']:.3f}" if sig.get("confidence") is not None else "not available"
    probs = "/".join(
        f"{sig[k]:.3f}" if sig.get(k) is not None else "n/a"
        for k in ("p_sell", "p_hold", "p_buy")
    )
    risk_sc = f"{sig['risk_score']:.1f}" if sig.get("risk_score") is not None else "not available"
    expl = sig.get("explanation") or ""
    line = (
        f"Signal (as-of {sig['trade_date']}, model {sig.get('model_version') or 'unknown'}): "
        f"{sig['signal']} | confidence={conf} | P(sell/hold/buy)={probs} | "
        f"risk={risk_sc} ({sig.get('risk_rating', 'Unknown')})"
    )
    if expl:
        line += f" | {expl}"
    return line


def _format_price_pred(pred: dict[str, Any] | None) -> str:
    if not pred or not pred.get("models"):
        return "Price Prediction: not available"
    parts: list[str] = []
    for m in pred["models"]:
        p_up = f"{m['prob_up']:.3f}" if m.get("prob_up") is not None else "n/a"
        p_ret = f"{m['pred_return'] * 100:+.2f}%" if m.get("pred_return") is not None else "n/a"
        parts.append(f"{m['model_name']}({m['horizon_days']}d): prob_up={p_up}, pred_return={p_ret}")
    return f"Price Prediction (as-of {pred['trade_date']}): " + "; ".join(parts)


def _format_sentiment(sent: float | None) -> str:
    if sent is None:
        return "Daily Sentiment: not available"
    return f"Daily Sentiment (3-day FinBERT mean): {sent:+.3f}"


def _format_article_line(cid: str, hit: Hit) -> str:
    date_str = hit.published_ist.strftime("%Y-%m-%d")
    source = _source_from_url(hit.url)
    sent_str = f"sentiment {hit.finbert_score:+.2f}" if hit.finbert_score is not None else "sentiment unscored"
    body = " ".join(hit.text.split())
    if len(body) > 280:
        body = body[:277] + "..."
    return f"[{cid}] {date_str} ({source}, {sent_str}): {body}"


def to_prompt_block(
    ctx: AnalysisContext,
    max_chars: int = LLM_CONTEXT_MAX_CHARS,
) -> str:
    """
    Format AnalysisContext into a compact prompt block within `max_chars`.
    If over budget, drops the lowest-scoring articles first.
    """
    header = (
        f"Stock: {ctx.symbol} ({ctx.company_name}) | Sector: {ctx.sector} | "
        f"As-of: {ctx.ds} 15:30 IST"
    )
    base_lines = [
        header,
        _format_fundamentals(ctx.fundamentals),
        _format_signal(ctx.signal),
        _format_price_pred(ctx.price_pred),
        _format_sentiment(ctx.sentiment),
    ]

    if not ctx.articles:
        block = "\n".join([*base_lines, f"News (last {RAG_LOOKBACK_DAYS}d): No recent news available"])
        return block[:max_chars] if len(block) > max_chars else block

    # Pair each article with its citation ID A1..An and drop lowest-scoring first if needed.
    indexed = [(idx, f"A{idx + 1}", hit) for idx, hit in enumerate(ctx.articles)]
    drop_order = sorted(indexed, key=lambda item: (item[2].score, -item[0]))
    kept_indices = {idx for idx, _, _ in indexed}

    def _render(active: set[int]) -> str:
        news_lines = [f"News (last {RAG_LOOKBACK_DAYS}d up to {ctx.ds} 15:30 IST):"]
        for idx, cid, hit in indexed:
            if idx in active:
                news_lines.append(_format_article_line(cid, hit))
        if len(news_lines) == 1:
            news_lines.append("No recent news available (trimmed to budget)")
        return "\n".join([*base_lines, *news_lines])

    rendered = _render(kept_indices)
    for idx, _, _ in drop_order:
        if len(rendered) <= max_chars:
            break
        kept_indices.remove(idx)
        rendered = _render(kept_indices)

    if len(rendered) > max_chars:
        rendered = rendered[:max_chars]
    return rendered


def numbers_in_context(
    ctx: AnalysisContext,
    max_chars: int = LLM_CONTEXT_MAX_CHARS,
) -> set[float]:
    """Return the set of every numeric value shown in the rendered prompt block."""
    block = to_prompt_block(ctx, max_chars=max_chars)
    # Remove ISO dates (2026-12-08) and citation tags ([A1]) before matching numbers.
    scrubbed = _DATE_TOKEN_RE.sub(" ", block)
    scrubbed = _CITATION_TAG_RE.sub(" ", scrubbed)
    numbers: set[float] = set()
    for token in _NUMBER_RE.findall(scrubbed):
        try:
            numbers.add(float(token.replace(",", "")))
        except ValueError:
            continue
    return numbers


def input_hash(
    ctx: AnalysisContext,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Compute SHA-256 of canonical JSON over cache-key context inputs."""
    sig = ctx.signal or {}
    raw_risk = sig.get("risk_score")
    payload = {
        "symbol": ctx.symbol,
        "ds": ctx.ds,
        "article_ids": [a.id for a in ctx.articles],
        "signal_model_version": sig.get("model_version") or None,
        "risk_score": round(float(raw_risk), 6) if raw_risk is not None else None,
        "prompt_version": prompt_version,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.context_builder",
        description="Build and print grounded LLM context block for one stock.",
    )
    parser.add_argument("--symbol", required=True, type=str, help="NSE ticker (e.g. RELIANCE).")
    parser.add_argument("--ds", required=True, type=str, help="As-of date (YYYY-MM-DD).")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=LLM_CONTEXT_MAX_CHARS,
        help="Prompt block char budget.",
    )
    args = parser.parse_args()

    context = build_context(args.symbol, args.ds)
    block = to_prompt_block(context, max_chars=args.max_chars)
    print(block)
    print(f"\n--- missing={context.missing} | chars={len(block)} | hash={input_hash(context)[:16]} ---")
