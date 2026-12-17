"""
src/rag/audit_news.py

Audit MongoDB news_articles BEFORE chunking/embedding and write reports/rag/news_audit.md.

Reports:
- Total articles and published_ist min/max
- Articles per day over the last 90 days
- Articles per ticker (top 15, bottom 15, and zero-article NIFTY 50 tickers)
- Share of articles with empty ticker[]
- Headline and summary length percentiles in characters and embedding-model tokens
- Duplicate headlines
- Share with FinBERT sentiment scored
- Share with empty summary
"""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import (
    EMBED_MODEL,
    HF_CACHE_DIR,
    NIFTY_50_TICKERS,
    PROJECT_ROOT,
    RAG_CHUNK_TOKENS,
)
from src.database.mongo_store import get_collection
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "rag" / "news_audit.md"


def _parse_datetime_ist(raw_val: Any, assume_utc: bool) -> datetime | None:
    """Parse a datetime or ISO string and convert to Asia/Kolkata."""
    if raw_val is None:
        return None
    dt: datetime | None = None
    if isinstance(raw_val, datetime):
        dt = raw_val
    elif isinstance(raw_val, str) and raw_val.strip():
        try:
            from dateutil import parser

            dt = parser.parse(raw_val)
        except Exception:
            dt = None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc if assume_utc else _IST)
    return dt.astimezone(_IST)


def _extract_published_ist(doc: dict[str, Any]) -> tuple[datetime | None, str]:
    """Return (published_ist, source_field) supporting published_ist and legacy published_at."""
    if doc.get("published_ist") is not None:
        parsed = _parse_datetime_ist(doc.get("published_ist"), assume_utc=False)
        if parsed is not None:
            return parsed, "published_ist"
    if doc.get("published_at") is not None:
        parsed = _parse_datetime_ist(doc.get("published_at"), assume_utc=True)
        if parsed is not None:
            return parsed, "published_at"
    return None, "missing"


def _extract_tickers(doc: dict[str, Any]) -> list[str]:
    """Extract normalized bare uppercase tickers from ticker[] or legacy tickers[]."""
    raw = doc.get("ticker") if doc.get("ticker") is not None else doc.get("tickers")
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return []

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        sym = str(item).strip().upper()
        if sym.endswith(".NS"):
            sym = sym[:-3]
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return cleaned


def _extract_text(doc: dict[str, Any]) -> tuple[str, str]:
    """Return (headline, summary) supporting CONTEXT.md and legacy _map_article keys."""
    headline = str(doc.get("headline") or doc.get("title") or "").strip()
    summary = str(doc.get("summary") or doc.get("content") or "").strip()
    return headline, summary


def _has_finbert(doc: dict[str, Any]) -> bool:
    """Return True when sentiment.finbert is present as a populated dict."""
    sentiment = doc.get("sentiment")
    return isinstance(sentiment, dict) and isinstance(sentiment.get("finbert"), dict)


def _percentiles(values: list[int], pcts: tuple[int, ...] = (0, 25, 50, 75, 90, 95, 99, 100)) -> dict[int, float]:
    """Compute linear-interpolated percentiles for a list of integers."""
    if not values:
        return {p: 0.0 for p in pcts}
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    result: dict[int, float] = {}
    for p in pcts:
        if n == 1:
            result[p] = float(sorted_vals[0])
            continue
        rank = (p / 100.0) * (n - 1)
        lo = int(rank)
        hi = min(lo + 1, n - 1)
        frac = rank - lo
        result[p] = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return result


def _load_embed_tokenizer():
    """Load only the tokenizer for settings.EMBED_MODEL (no full model weights)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(EMBED_MODEL, cache_dir=str(HF_CACHE_DIR))


def _token_count(tokenizer: Any, text: str) -> int:
    """Count embedding-model subword tokens without truncation."""
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=False))


def _pct_row(label: str, stats: dict[int, float]) -> str:
    return (
        f"| {label} | {stats[0]:.0f} | {stats[25]:.1f} | {stats[50]:.1f} | "
        f"{stats[75]:.1f} | {stats[90]:.1f} | {stats[95]:.1f} | {stats[99]:.1f} | {stats[100]:.0f} |"
    )


def build_audit_report(docs: list[dict[str, Any]], tokenizer: Any) -> tuple[str, dict[str, Any]]:
    """Compute audit statistics over MongoDB documents and format Markdown report."""
    total = len(docs)
    nifty_universe = sorted(sym[:-3] if sym.endswith(".NS") else sym for sym in NIFTY_50_TICKERS)

    pub_dates_ist: list[datetime] = []
    pub_source_counts: Counter[str] = Counter()
    day_counts: Counter[date] = Counter()
    ticker_counts: Counter[str] = Counter()

    empty_ticker_count = 0
    empty_summary_count = 0
    finbert_scored_count = 0

    headline_chars: list[int] = []
    summary_chars: list[int] = []
    combined_chars: list[int] = []
    headline_tokens: list[int] = []
    summary_tokens: list[int] = []
    combined_tokens: list[int] = []

    exact_headlines: Counter[str] = Counter()
    norm_headlines: Counter[str] = Counter()

    for doc in docs:
        dt_ist, pub_src = _extract_published_ist(doc)
        pub_source_counts[pub_src] += 1
        if dt_ist is not None:
            pub_dates_ist.append(dt_ist)
            day_counts[dt_ist.date()] += 1

        tickers = _extract_tickers(doc)
        if not tickers:
            empty_ticker_count += 1
        for tk in tickers:
            ticker_counts[tk] += 1

        if _has_finbert(doc):
            finbert_scored_count += 1

        headline, summary = _extract_text(doc)
        if not summary:
            empty_summary_count += 1

        if headline:
            exact_headlines[headline] += 1
            norm_headlines[" ".join(headline.lower().split())] += 1

        combined = f"{headline}\n{summary}".strip() if summary else headline

        headline_chars.append(len(headline))
        summary_chars.append(len(summary))
        combined_chars.append(len(combined))

        headline_tokens.append(_token_count(tokenizer, headline))
        summary_tokens.append(_token_count(tokenizer, summary))
        combined_tokens.append(_token_count(tokenizer, combined))

    min_dt = min(pub_dates_ist).isoformat() if pub_dates_ist else "N/A"
    max_dt = max(pub_dates_ist).isoformat() if pub_dates_ist else "N/A"

    # Last 90 days anchored on the latest article date (falls back to today IST if empty).
    window_end = max(pub_dates_ist).date() if pub_dates_ist else datetime.now(_IST).date()
    window_start = window_end - timedelta(days=89)
    last_90_days = [
        (window_start + timedelta(days=offset), day_counts.get(window_start + timedelta(days=offset), 0))
        for offset in range(90)
    ]
    last_90_total = sum(c for _, c in last_90_days)
    last_90_active = [(d, c) for d, c in last_90_days if c > 0]

    # Ticker distributions: NIFTY 50 + any extra tags present in MongoDB.
    all_seen_tickers = set(nifty_universe) | set(ticker_counts.keys())
    all_ranked_desc = sorted(all_seen_tickers, key=lambda s: (-ticker_counts[s], s))
    top_15 = [(s, ticker_counts[s]) for s in all_ranked_desc[:15]]

    nifty_ranked_asc = sorted(nifty_universe, key=lambda s: (ticker_counts[s], s))
    bottom_15_nifty = [(s, ticker_counts[s]) for s in nifty_ranked_asc[:15]]
    nonzero_ranked_asc = sorted(
        (s for s in all_seen_tickers if ticker_counts[s] > 0),
        key=lambda s: (ticker_counts[s], s),
    )
    bottom_15_nonzero = [(s, ticker_counts[s]) for s in nonzero_ranked_asc[:15]]
    zero_tickers = [s for s in nifty_universe if ticker_counts[s] == 0]
    non_nifty_tickers = sorted(s for s in ticker_counts if s not in set(nifty_universe))

    # Duplicate headlines
    dup_exact_groups = {h: c for h, c in exact_headlines.items() if c > 1}
    dup_norm_groups = {h: c for h, c in norm_headlines.items() if c > 1}
    dup_exact_extra = sum(c - 1 for c in dup_exact_groups.values())
    dup_norm_extra = sum(c - 1 for c in dup_norm_groups.values())

    def _share(count: int) -> str:
        pct = (100.0 * count / total) if total else 0.0
        return f"{count} / {total} ({pct:.1f}%)"

    over_chunk_limit = sum(1 for t in combined_tokens if t > RAG_CHUNK_TOKENS)

    lines: list[str] = [
        "# News Corpus Audit (Step 2.4-S0)",
        "",
        f"- **Generated (IST)**: {datetime.now(_IST).isoformat(timespec='seconds')}",
        f"- **Tokenizer**: `{EMBED_MODEL}`",
        f"- **Target chunk budget**: `{RAG_CHUNK_TOKENS}` tokens",
        "",
        "## Overview & Coverage",
        "",
        f"- **Total articles**: {total}",
        f"- **published_ist min**: `{min_dt}`",
        f"- **published_ist max**: `{max_dt}`",
        f"- **Date source breakdown**: `published_ist`={pub_source_counts['published_ist']}, "
        f"`published_at` (UTC->IST fallback)={pub_source_counts['published_at']}, "
        f"missing={pub_source_counts['missing']}",
        f"- **Share with empty `ticker[]`**: {_share(empty_ticker_count)}",
        f"- **Share with empty `summary`**: {_share(empty_summary_count)}",
        f"- **Share with FinBERT sentiment scored**: {_share(finbert_scored_count)}",
        f"- **Combined (headline + summary) > {RAG_CHUNK_TOKENS} tokens**: {_share(over_chunk_limit)}",
        "",
        "## Duplicate Headlines",
        "",
        f"- **Exact duplicate groups**: {len(dup_exact_groups)} (extra rows: {dup_exact_extra})",
        f"- **Normalized (casefold/whitespace) duplicate groups**: {len(dup_norm_groups)} (extra rows: {dup_norm_extra})",
    ]
    if dup_norm_groups:
        lines.append("")
        lines.append("| Normalized headline | Count |")
        lines.append("|---|---:|")
        for h, c in sorted(dup_norm_groups.items(), key=lambda kv: (-kv[1], kv[0]))[:15]:
            safe_h = h.replace("|", "\\|")
            lines.append(f"| {safe_h} | {c} |")

    lines.extend([
        "",
        f"## Articles Per Day — Last 90 Days (`{window_start}` to `{window_end}`)",
        "",
        f"- **Articles in 90-day window**: {last_90_total}",
        f"- **Active days in 90-day window**: {len(last_90_active)} / 90",
        "",
    ])
    if last_90_active:
        lines.append("| Date (IST) | Articles |")
        lines.append("|---|---:|")
        for d, c in reversed(last_90_active):
            lines.append(f"| {d.isoformat()} | {c} |")
    else:
        lines.append("_No articles in the last 90 days._")

    lines.extend([
        "",
        "## Articles Per Ticker",
        "",
        "### Top 15 Tickers",
        "",
        "| Rank | Ticker | Articles |",
        "|---:|---|---:|",
    ])
    for idx, (sym, cnt) in enumerate(top_15, start=1):
        lines.append(f"| {idx} | `{sym}` | {cnt} |")

    lines.extend([
        "",
        "### Bottom 15 Active Tickers (>0 articles)",
        "",
        "| Rank | Ticker | Articles |",
        "|---:|---|---:|",
    ])
    if bottom_15_nonzero:
        for idx, (sym, cnt) in enumerate(bottom_15_nonzero, start=1):
            lines.append(f"| {idx} | `{sym}` | {cnt} |")
    else:
        lines.append("_No tickers with >0 articles._")

    lines.extend([
        "",
        "### Bottom 15 NIFTY 50 Tickers (including zeros)",
        "",
        "| Rank | Ticker | Articles |",
        "|---:|---|---:|",
    ])
    for idx, (sym, cnt) in enumerate(bottom_15_nifty, start=1):
        lines.append(f"| {idx} | `{sym}` | {cnt} |")

    lines.extend([
        "",
        f"### NIFTY 50 Tickers with Zero Articles ({len(zero_tickers)} / {len(nifty_universe)})",
        "",
        ", ".join(f"`{s}`" for s in zero_tickers) if zero_tickers else "_None_",
    ])
    if non_nifty_tickers:
        lines.extend([
            "",
            f"### Non-NIFTY 50 Tickers Found in MongoDB ({len(non_nifty_tickers)})",
            "",
            ", ".join(f"`{s}` ({ticker_counts[s]})" for s in non_nifty_tickers),
        ])

    lines.extend([
        "",
        "## Text Length Percentiles (Characters & Embedding-Model Tokens)",
        "",
        "| Field / Unit | Min | P25 | P50 | P75 | P90 | P95 | P99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _pct_row("headline (chars)", _percentiles(headline_chars)),
        _pct_row("headline (tokens)", _percentiles(headline_tokens)),
        _pct_row("summary (chars)", _percentiles(summary_chars)),
        _pct_row("summary (tokens)", _percentiles(summary_tokens)),
        _pct_row("headline+summary (chars)", _percentiles(combined_chars)),
        _pct_row("headline+summary (tokens)", _percentiles(combined_tokens)),
        "",
    ])

    summary_stats = {
        "total_articles": total,
        "min_published_ist": min_dt,
        "max_published_ist": max_dt,
        "empty_ticker_count": empty_ticker_count,
        "empty_summary_count": empty_summary_count,
        "finbert_scored_count": finbert_scored_count,
        "zero_article_nifty_count": len(zero_tickers),
        "max_combined_tokens": max(combined_tokens) if combined_tokens else 0,
    }
    return "\n".join(lines), summary_stats


def run_audit(output_path: Path | None = None) -> dict[str, Any]:
    """Read MongoDB news_articles, build audit report, and write it to disk."""
    target = output_path or DEFAULT_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    col = get_collection()
    docs = list(col.find({}))
    logger.info("Loaded %d articles from MongoDB collection '%s'", len(docs), col.name)

    tokenizer = _load_embed_tokenizer()
    report_md, summary_stats = build_audit_report(docs, tokenizer)
    target.write_text(report_md, encoding="utf-8")
    logger.info("Wrote news audit report to %s (%s)", target, summary_stats)
    return {"report_path": str(target), **summary_stats}


if __name__ == "__main__":
    result = run_audit()
    print(f"Audit report written to: {result['report_path']}")
    print(f"Total articles         : {result['total_articles']}")
    print(f"published_ist range    : {result['min_published_ist']} .. {result['max_published_ist']}")
    print(f"Empty ticker[]         : {result['empty_ticker_count']}")
    print(f"Empty summary          : {result['empty_summary_count']}")
    print(f"FinBERT scored         : {result['finbert_scored_count']}")
    print(f"Zero-article NIFTY 50  : {result['zero_article_nifty_count']}")
    print(f"Max combined tokens    : {result['max_combined_tokens']}")
