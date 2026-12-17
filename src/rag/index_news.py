"""
src/rag/index_news.py

Incremental (idempotent) indexer from MongoDB news_articles -> ChromaDB news_chunks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import EMBED_MODEL
from src.database.mongo_store import get_collection
from src.rag.chunking import _parse_published_utc, chunk_articles
from src.rag.embedder import Embedder
from src.rag.vector_store import NewsVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")


def _parse_since_utc(since: str | None) -> datetime | None:
    """Parse YYYY-MM-DD (IST midnight) and convert to UTC."""
    if since is None:
        return None
    try:
        dt_date = datetime.strptime(since.strip(), "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Invalid --since date {since!r}; expected YYYY-MM-DD") from exc
    return dt_date.replace(tzinfo=_IST).astimezone(timezone.utc)


def _find_existing_ids(
    store: NewsVectorStore,
    candidate_ids: list[str],
    batch_size: int = 500,
) -> set[str]:
    """Return the subset of candidate_ids already stored in Chroma."""
    existing: set[str] = set()
    if store.count() == 0:
        return existing
    for start in range(0, len(candidate_ids), batch_size):
        res = store.get(candidate_ids[start : start + batch_size], include=[])
        existing.update(res.get("ids") or [])
    return existing


def index_news(
    since: str | None = None,
    rebuild: bool = False,
    batch: int = 64,
    *,
    mongo_collection: Any | None = None,
    vector_store: NewsVectorStore | None = None,
    embedder: Embedder | None = None,
) -> dict[str, int]:
    """
    Read articles from MongoDB, chunk them, skip IDs already in Chroma,
    embed remaining chunks, and upsert into NewsVectorStore.
    """
    if batch <= 0:
        raise ValueError(f"batch must be > 0, got {batch}")

    since_utc = _parse_since_utc(since)
    emb = embedder or Embedder(model_name=EMBED_MODEL)
    store = vector_store or NewsVectorStore(embed_model=emb.model_name, rebuild=rebuild)

    col = mongo_collection if mongo_collection is not None else get_collection()
    docs = list(col.find({}))

    if since_utc is not None:
        filtered: list[dict[str, Any]] = []
        for doc in docs:
            dt_utc = _parse_published_utc(doc)
            if dt_utc is not None and dt_utc >= since_utc:
                filtered.append(doc)
        docs = filtered

    chunk_batch = chunk_articles(docs, tokenizer=emb.tokenizer)
    articles_skipped = (
        chunk_batch.skipped_empty_text
        + chunk_batch.skipped_bad_timestamp
        + chunk_batch.skipped_missing_url
    )

    candidate_ids = [rec["id"] for rec in chunk_batch.records]
    existing_ids = _find_existing_ids(store, candidate_ids)
    new_records = [rec for rec in chunk_batch.records if rec["id"] not in existing_ids]
    chunks_skipped = len(chunk_batch.records) - len(new_records)

    chunks_new = 0
    for start in range(0, len(new_records), batch):
        batch_recs = new_records[start : start + batch]
        vectors = emb.embed_documents(
            [rec["document"] for rec in batch_recs],
            batch_size=min(batch, 32),
        )
        chunks_new += store.upsert_chunks(batch_recs, vectors)

    summary = {
        "articles": len(docs),
        "chunks_new": chunks_new,
        "chunks_skipped": chunks_skipped,
        "articles_skipped": articles_skipped,
    }
    logger.info("index_news completed: %s (total_in_chroma=%d)", summary, store.count())
    return summary


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    """CLI entrypoint for indexing MongoDB news articles into Chroma."""
    parser = argparse.ArgumentParser(
        prog=prog or "python -m src.rag.index_news",
        description="Embed and index MongoDB news_articles into ChromaDB.",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Optional IST start date filter (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the Chroma collection before indexing.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=64,
        help="Upsert batch size (default: 64).",
    )
    args = parser.parse_args(argv)

    try:
        summary = index_news(since=args.since, rebuild=args.rebuild, batch=args.batch)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Index summary: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
