"""
src/rag/retriever.py

Filtered semantic search over ChromaDB news_chunks (Step 2.4-S3).
Enforces strict as-of look-ahead bounds (<= ds 15:30 IST), ticker flags,
FinBERT sentiment bounds, and near-duplicate suppression.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import re
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from config.settings import GROUP_ALIASES, NIFTY_50_TICKERS, RAG_TOP_K
from src.data_ingestion.ticker_matcher import _TICKER_PATTERN, extract_tickers
from src.rag.embedder import Embedder
from src.rag.vector_store import NewsVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
_DEDUPE_COSINE_THRESHOLD = 0.95

VALID_TICKERS: tuple[str, ...] = tuple(
    sorted(sym[:-3] if sym.endswith(".NS") else sym for sym in NIFTY_50_TICKERS)
)
_VALID_TICKER_SET: frozenset[str] = frozenset(VALID_TICKERS)


@dataclass
class Hit:
    """Single retrieved news chunk with similarity score and IST timestamp."""

    id: str
    url: str
    headline: str
    text: str
    score: float
    published_ist: datetime
    tickers: list[str]
    finbert_score: float | None


def validate_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalize ticker symbols and raise ValueError if any are outside NIFTY_50_TICKERS."""
    normalized: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []

    for raw in tickers:
        sym = str(raw).strip().upper()
        if sym.endswith(".NS"):
            sym = sym[:-3]
        if not sym:
            continue
        if sym not in _VALID_TICKER_SET:
            unknown.append(sym)
            continue
        if sym not in seen:
            seen.add(sym)
            normalized.append(sym)

    if unknown:
        raise ValueError(
            f"Unknown ticker(s): {unknown}. Valid tickers: {', '.join(VALID_TICKERS)}"
        )
    return normalized


def resolve_query_tickers(text: str) -> list[str]:
    """
    Resolve NSE ticker symbols mentioned in free text via:
    1) ticker_matcher word-boundary company matching,
    2) GROUP_ALIASES (Adani, Tata, HDFC) on remaining unmatched text,
    3) exact standalone NIFTY 50 ticker symbols.
    """
    if not text or not text.strip():
        return []

    resolved: set[str] = set(extract_tickers(text))

    # Mask specific company-name matches before applying group aliases so
    # e.g. 'HDFC Bank' stays ['HDFCBANK'] while 'HDFC Group' expands.
    masked_text = _TICKER_PATTERN.sub(" ", text)
    if GROUP_ALIASES:
        alias_keys = sorted(GROUP_ALIASES.keys(), key=len, reverse=True)
        alias_re = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in alias_keys) + r")\b",
            flags=re.IGNORECASE,
        )
        for match in alias_re.findall(masked_text):
            resolved.update(GROUP_ALIASES[match.upper()])

    for sym in VALID_TICKERS:
        flags = 0 if len(sym) <= 2 or "&" in sym else re.IGNORECASE
        if re.search(rf"(?<!\w){re.escape(sym)}(?!\w)", text, flags=flags):
            resolved.add(sym)

    return validate_tickers(sorted(resolved))


def _resolve_as_of_ist(as_of: str | date | datetime) -> datetime:
    """Resolve `as_of` to a timezone-aware IST datetime (ds -> ds 15:30 IST)."""
    if isinstance(as_of, datetime):
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError(
                f"Naive as_of datetime without timezone is not allowed: {as_of!r}"
            )
        return as_of.astimezone(_IST)

    if isinstance(as_of, date):
        return datetime.combine(as_of, time(15, 30), tzinfo=_IST)

    if isinstance(as_of, str):
        text = as_of.strip()
        try:
            d = datetime.strptime(text, "%Y-%m-%d").date()
            return datetime.combine(d, time(15, 30), tzinfo=_IST)
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid as_of={as_of!r}; expected YYYY-MM-DD or ISO-8601 timestamp"
            ) from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(
                f"Naive as_of timestamp without timezone is not allowed: {as_of!r}"
            )
        return dt.astimezone(_IST)

    raise TypeError(f"Unsupported as_of type: {type(as_of).__name__}")


def _extract_headline(text: str, meta: dict[str, Any]) -> str:
    """Extract concise headline from metadata or chunk document text."""
    raw = meta.get("headline")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    first_part = cleaned.split(". ", 1)[0].strip()
    if len(first_part) > 140:
        return first_part[:137] + "..."
    return first_part


def _parse_tickers_from_meta(meta: dict[str, Any]) -> list[str]:
    tickers_str = str(meta.get("tickers_str") or "")
    if tickers_str:
        return [tok for tok in tickers_str.split("|") if tok]
    return sorted(
        key[3:] for key, val in meta.items() if key.startswith("tk_") and val is True
    )


def _normalize_vec(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return None
    return arr / norm


def search_news(
    query: str,
    *,
    as_of: str | date | datetime,
    tickers: Sequence[str] | None = None,
    days: int = 7,
    max_finbert: float | None = None,
    min_finbert: float | None = None,
    k: int = RAG_TOP_K,
    dedupe: bool = True,
    store: NewsVectorStore | None = None,
    embedder: Embedder | None = None,
) -> list[Hit]:
    """
    Search indexed news chunks with strict as-of look-ahead, ticker, and
    FinBERT sentiment filters, then deduplicate near-identical hits.
    """
    if days < 0:
        raise ValueError(f"days must be >= 0, got {days}")
    if k <= 0:
        return []
    if min_finbert is not None and max_finbert is not None and min_finbert > max_finbert:
        raise ValueError(
            f"min_finbert ({min_finbert}) cannot exceed max_finbert ({max_finbert})"
        )

    as_of_ist = _resolve_as_of_ist(as_of)
    end_ts = int(as_of_ist.astimezone(timezone.utc).timestamp())
    start_ts = int((as_of_ist - timedelta(days=days)).astimezone(timezone.utc).timestamp())

    clauses: list[dict[str, Any]] = [
        {"published_ts": {"$lte": end_ts}},
        {"published_ts": {"$gte": start_ts}},
    ]

    clean_tickers: list[str] = []
    if tickers is not None:
        clean_tickers = validate_tickers(tickers)
        if len(clean_tickers) == 1:
            clauses.append({f"tk_{clean_tickers[0]}": True})
        elif len(clean_tickers) > 1:
            clauses.append({"$or": [{f"tk_{sym}": True} for sym in clean_tickers]})

    if max_finbert is not None:
        clauses.append({"finbert_score": {"$lte": float(max_finbert)}})
    if min_finbert is not None:
        clauses.append({"finbert_score": {"$gte": float(min_finbert)}})

    where: dict[str, Any] = {"$and": clauses}

    active_embedder = embedder or Embedder()
    active_store = store or NewsVectorStore(embed_model=active_embedder.model_name)

    if active_store.count() == 0:
        return []

    query_vec = active_embedder.embed_query(query)
    fetch_k = max(3 * k, k)
    raw = active_store.query(
        query_vec,
        n=fetch_k,
        where=where,
        include=["documents", "metadatas", "distances", "embeddings"],
    )

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]
    embs_outer = raw.get("embeddings")
    embs = embs_outer[0] if embs_outer is not None and len(embs_outer) > 0 else [None] * len(ids)

    hits: list[Hit] = []
    seen_urls: set[str] = set()
    kept_vecs: list[np.ndarray] = []

    for chunk_id, doc_text, meta, dist, raw_emb in zip(ids, docs, metas, dists, embs):
        meta_dict = meta or {}
        url = str(meta_dict.get("url") or "")
        unit_vec = _normalize_vec(raw_emb)

        if dedupe:
            if url and url in seen_urls:
                continue
            if unit_vec is not None and kept_vecs:
                if any(float(np.dot(unit_vec, prev)) > _DEDUPE_COSINE_THRESHOLD for prev in kept_vecs):
                    continue

        pub_ts = int(meta_dict["published_ts"])
        pub_ist = datetime.fromtimestamp(pub_ts, tz=timezone.utc).astimezone(_IST)
        raw_fb = meta_dict.get("finbert_score")
        fb_score = float(raw_fb) if raw_fb is not None else None
        doc_str = str(doc_text or "")

        hits.append(
            Hit(
                id=str(chunk_id),
                url=url,
                headline=_extract_headline(doc_str, meta_dict),
                text=doc_str,
                score=round(1.0 - float(dist), 6),
                published_ist=pub_ist,
                tickers=_parse_tickers_from_meta(meta_dict),
                finbert_score=fb_score,
            )
        )
        if url:
            seen_urls.add(url)
        if unit_vec is not None:
            kept_vecs.append(unit_vec)
        if len(hits) >= k:
            break

    logger.info(
        "search_news(as_of=%s, days=%d, tickers=%s, max_fb=%s, min_fb=%s) -> %d hits (candidates=%d)",
        as_of_ist.isoformat(timespec="minutes"),
        days,
        clean_tickers or None,
        max_finbert,
        min_finbert,
        len(hits),
        len(ids),
    )
    return hits


def _format_hits_table(hits: Sequence[Hit]) -> str:
    """Format hits as a plain-text table (score, date, tickers, headline)."""
    if not hits:
        return "No matching hits."
    header = f"{'SCORE':>6}  {'DATE (IST)':<16}  {'TICKERS':<22}  HEADLINE"
    sep = "-" * 92
    rows = [header, sep]
    for h in hits:
        date_str = h.published_ist.strftime("%Y-%m-%d %H:%M")
        tks = ",".join(h.tickers)[:22] if h.tickers else "-"
        head = h.headline if len(h.headline) <= 68 else h.headline[:65] + "..."
        rows.append(f"{h.score:6.3f}  {date_str:<16}  {tks:<22}  {head}")
    return "\n".join(rows)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.retriever",
        description="Filtered semantic search over indexed news chunks.",
    )
    parser.add_argument("query", type=str, help="Semantic search query.")
    parser.add_argument("--ds", required=True, type=str, help="As-of IST date (YYYY-MM-DD).")
    parser.add_argument("--days", type=int, default=7, help="Lookback window in days (default: 7).")
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Optional comma-separated ticker filter (overrides query alias resolution).",
    )
    parser.add_argument(
        "--max-sentiment",
        type=float,
        default=None,
        help="Maximum FinBERT score (inclusive).",
    )
    parser.add_argument(
        "--min-sentiment",
        type=float,
        default=None,
        help="Minimum FinBERT score (inclusive).",
    )
    parser.add_argument("--k", type=int, default=RAG_TOP_K, help="Max hits to return.")
    parser.add_argument("--no-dedupe", action="store_true", help="Disable URL/cosine deduplication.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    if args.tickers is not None:
        explicit = [t.strip() for t in args.tickers.split(",") if t.strip()]
        ticker_filter = validate_tickers(explicit) if explicit else None
    else:
        resolved = resolve_query_tickers(args.query)
        ticker_filter = resolved if resolved else None

    results = search_news(
        args.query,
        as_of=args.ds,
        tickers=ticker_filter,
        days=args.days,
        max_finbert=args.max_sentiment,
        min_finbert=args.min_sentiment,
        k=args.k,
        dedupe=not args.no_dedupe,
    )
    print(f"Resolved tickers filter: {ticker_filter}")
    print(_format_hits_table(results))
