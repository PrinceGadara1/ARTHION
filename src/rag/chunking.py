"""
src/rag/chunking.py

Convert MongoDB news articles into deterministic, metadata-rich chunks ready
for ChromaDB indexing (Step 2.4-S1).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import re
from typing import Any

from config.settings import (
    EMBED_MODEL,
    HF_CACHE_DIR,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_TOKENS,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class ChunkBatchResult:
    """Chunk records and skip counters for a batch of articles."""

    records: list[dict[str, Any]]
    total_articles: int
    chunked_articles: int
    skipped_empty_text: int
    skipped_bad_timestamp: int
    skipped_missing_url: int


def _clean_text(raw: Any) -> str:
    """Strip HTML tags, unescape entities, and collapse whitespace."""
    if raw is None:
        return ""
    text = _HTML_TAG_RE.sub(" ", str(raw))
    text = html.unescape(text)
    return " ".join(text.split())


def article_to_text(article: dict[str, Any]) -> str:
    """
    Build clean indexable text from an article dict.

    Uses `headline` + '. ' + `summary` (falling back to legacy `title`/`content`),
    stripping HTML and collapsing whitespace. Returns '' if both are empty.
    """
    headline = _clean_text(article.get("headline") or article.get("title"))
    summary = _clean_text(article.get("summary") or article.get("content"))
    if headline and summary:
        return f"{headline}. {summary}"
    return headline or summary


def _encode_tokens(tokenizer: Any, text: str) -> list[int]:
    """Encode text to token ids without truncation across HF or fake tokenizers."""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False, truncation=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    """Decode token ids back to text across HF or fake tokenizers."""
    try:
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    except TypeError:
        decoded = tokenizer.decode(token_ids)
    return " ".join(str(decoded).split())


def chunk_text(
    text: str,
    tokenizer: Any,
    size: int = RAG_CHUNK_TOKENS,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping token-window chunks decoded back to strings.

    Raises ValueError if size <= 0, overlap < 0, or overlap >= size.
    A non-empty text shorter than `size` returns exactly one chunk.
    """
    if size <= 0:
        raise ValueError(f"size must be > 0, got size={size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got overlap={overlap}")
    if overlap >= size:
        raise ValueError(
            f"Invalid chunk parameters: overlap ({overlap}) must be < size ({size})"
        )

    cleaned = " ".join(text.split()) if text else ""
    if not cleaned:
        return []

    token_ids = _encode_tokens(tokenizer, cleaned)
    if not token_ids:
        return []
    if len(token_ids) <= size:
        chunk = _decode_tokens(tokenizer, token_ids)
        return [chunk] if chunk else []

    step = size - overlap
    chunks: list[str] = []
    start = 0
    total_tokens = len(token_ids)
    while start < total_tokens:
        end = min(start + size, total_tokens)
        chunk = _decode_tokens(tokenizer, token_ids[start:end])
        if chunk:
            chunks.append(chunk)
        if end >= total_tokens:
            break
        start += step
    return chunks


def _parse_datetime(raw_val: Any) -> datetime | None:
    """Parse a datetime object or ISO/date string, returning None if unparsable."""
    if isinstance(raw_val, datetime):
        return raw_val
    if isinstance(raw_val, str) and raw_val.strip():
        text = raw_val.strip()
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            pass
        try:
            from dateutil import parser

            return parser.parse(text)
        except Exception:
            return None
    return None


def _parse_published_utc(article: dict[str, Any]) -> datetime | None:
    """
    Resolve article publication timestamp in UTC.

    If `published_ist` is provided, it MUST be timezone-aware; a naive
    `published_ist` raises ValueError instead of silently assuming UTC.
    Falls back to legacy `published_at` (documented UTC in mongo_store.py)
    only when `published_ist` is absent. Returns None if missing or unparsable.
    """
    if "published_ist" in article and article["published_ist"] is not None:
        raw_ist = article["published_ist"]
        dt = _parse_datetime(raw_ist)
        if dt is None:
            return None
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(
                f"Naive published_ist without timezone is not allowed: {raw_ist!r}"
            )
        return dt.astimezone(timezone.utc)

    if "published_at" in article and article["published_at"] is not None:
        dt = _parse_datetime(article["published_at"])
        if dt is None:
            return None
        if dt.tzinfo is None or dt.utcoffset() is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    return None


def _extract_tickers(article: dict[str, Any]) -> list[str]:
    """Extract sorted, deduplicated bare uppercase tickers from ticker[]/tickers[]."""
    raw = article.get("ticker") if article.get("ticker") is not None else article.get("tickers")
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        return []

    cleaned: set[str] = set()
    for item in items:
        sym = str(item).strip().upper()
        if sym.endswith(".NS"):
            sym = sym[:-3]
        if sym:
            cleaned.add(sym)
    return sorted(cleaned)


def _extract_finbert_score(article: dict[str, Any]) -> float | None:
    """Return float sentiment.finbert.score if present and numeric, else None."""
    sentiment = article.get("sentiment")
    if not isinstance(sentiment, dict):
        return None
    finbert = sentiment.get("finbert")
    if not isinstance(finbert, dict):
        return None
    raw_score = finbert.get("score")
    if raw_score is None or isinstance(raw_score, bool):
        return None
    try:
        return float(raw_score)
    except (TypeError, ValueError):
        return None


def _make_records_with_reason(
    article: dict[str, Any],
    tokenizer: Any,
    size: int = RAG_CHUNK_TOKENS,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> tuple[list[dict[str, Any]], str | None]:
    """
    Build Chroma-ready chunk records and return (records, skip_reason).

    Raises ValueError on a naive published_ist or invalid chunking parameters.
    """
    url = str(article.get("url") or "").strip()
    if not url:
        return [], "missing_url"

    dt_utc = _parse_published_utc(article)
    if dt_utc is None:
        return [], "bad_timestamp"

    text = article_to_text(article)
    if not text:
        return [], "empty_text"

    chunks = chunk_text(text, tokenizer=tokenizer, size=size, overlap=overlap)
    if not chunks:
        return [], "empty_text"

    url_prefix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    source = str(article.get("source") or "").strip()
    published_ts = int(dt_utc.timestamp())
    published_date = int(dt_utc.strftime("%Y%m%d"))
    tickers = _extract_tickers(article)
    tickers_str = f"|{'|'.join(tickers)}|" if tickers else ""
    finbert_score = _extract_finbert_score(article)
    n_chunks = len(chunks)

    records: list[dict[str, Any]] = []
    for idx, doc_text in enumerate(chunks):
        metadata: dict[str, str | int | float | bool] = {
            "url": url,
            "source": source,
            "published_ts": published_ts,
            "published_date": published_date,
            "tickers_str": tickers_str,
            "chunk_index": idx,
            "n_chunks": n_chunks,
        }
        for sym in tickers:
            metadata[f"tk_{sym}"] = True
        if finbert_score is not None:
            metadata["finbert_score"] = finbert_score

        records.append(
            {
                "id": f"{url_prefix}:{idx}",
                "document": doc_text,
                "metadata": metadata,
            }
        )
    return records, None


def make_chunk_records(
    article: dict[str, Any],
    tokenizer: Any,
    size: int = RAG_CHUNK_TOKENS,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Build deterministic Chroma-ready chunk dicts {id, document, metadata}.

    Returns [] if the article has no url, no text, or no parsable timestamp.
    Raises ValueError on a naive published_ist or invalid chunking parameters.
    """
    records, _ = _make_records_with_reason(
        article, tokenizer=tokenizer, size=size, overlap=overlap
    )
    return records


def chunk_articles(
    articles: list[dict[str, Any]],
    tokenizer: Any,
    size: int = RAG_CHUNK_TOKENS,
    overlap: int = RAG_CHUNK_OVERLAP,
) -> ChunkBatchResult:
    """
    Chunk a batch of articles while skipping and counting invalid items.

    Naive `published_ist` timestamps still raise ValueError explicitly.
    """
    if size <= 0:
        raise ValueError(f"size must be > 0, got size={size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got overlap={overlap}")
    if overlap >= size:
        raise ValueError(
            f"Invalid chunk parameters: overlap ({overlap}) must be < size ({size})"
        )

    records: list[dict[str, Any]] = []
    chunked_articles = 0
    skip_counts = {"empty_text": 0, "bad_timestamp": 0, "missing_url": 0}

    for article in articles:
        art_records, reason = _make_records_with_reason(
            article, tokenizer=tokenizer, size=size, overlap=overlap
        )
        if reason is not None:
            skip_counts[reason] += 1
            continue
        chunked_articles += 1
        records.extend(art_records)

    logger.info(
        "Chunked %d/%d articles -> %d chunks (skipped: empty_text=%d, bad_ts=%d, missing_url=%d)",
        chunked_articles,
        len(articles),
        len(records),
        skip_counts["empty_text"],
        skip_counts["bad_timestamp"],
        skip_counts["missing_url"],
    )
    return ChunkBatchResult(
        records=records,
        total_articles=len(articles),
        chunked_articles=chunked_articles,
        skipped_empty_text=skip_counts["empty_text"],
        skipped_bad_timestamp=skip_counts["bad_timestamp"],
        skipped_missing_url=skip_counts["missing_url"],
    )


def sample_chunks_from_mongo(sample_size: int = 5) -> dict[str, Any]:
    """Read MongoDB news_articles (read-only) and build up to `sample_size` chunk records."""
    from transformers import AutoTokenizer

    from src.database.mongo_store import get_collection

    col = get_collection()
    docs = list(col.find({}).limit(max(sample_size * 2, sample_size)))
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, cache_dir=str(HF_CACHE_DIR))
    batch = chunk_articles(docs, tokenizer=tokenizer)
    return {
        "samples": batch.records[:sample_size],
        "total_articles_read": batch.total_articles,
        "total_chunks": len(batch.records),
        "skipped_empty_text": batch.skipped_empty_text,
        "skipped_bad_timestamp": batch.skipped_bad_timestamp,
        "skipped_missing_url": batch.skipped_missing_url,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk MongoDB news articles (read-only sample).")
    parser.add_argument(
        "--sample",
        type=int,
        default=5,
        help="Number of chunk records to print (default: 5; no DB writes).",
    )
    args = parser.parse_args()

    result = sample_chunks_from_mongo(sample_size=args.sample)
    print(
        f"Articles read: {result['total_articles_read']}, "
        f"chunks built: {result['total_chunks']}, "
        f"skipped (empty_text={result['skipped_empty_text']}, "
        f"bad_ts={result['skipped_bad_timestamp']}, "
        f"missing_url={result['skipped_missing_url']})"
    )
    print(json.dumps(result["samples"], indent=2))
