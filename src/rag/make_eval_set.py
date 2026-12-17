"""
src/rag/make_eval_set.py

Sample up to 40 articles stratified across tickers from MongoDB news_articles
and write data/rag_eval/queries.csv with empty `query` cells for manual
paraphrased evaluation questions (Step 2.4-S4).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
import sys
from typing import Any

from config.settings import PROJECT_ROOT, RANDOM_SEED
from src.database.mongo_store import get_collection
from src.rag.chunking import _clean_text, _extract_tickers
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_EVAL_CSV = PROJECT_ROOT / "data" / "rag_eval" / "queries.csv"
CSV_COLUMNS = ["query_id", "source_url", "draft_query", "query", "relevant_urls"]


def sample_stratified_articles(
    articles: list[dict[str, Any]],
    n: int = 40,
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """
    Sample up to `n` unique-URL articles stratified across tickers via round-robin.
    """
    if n <= 0 or not articles:
        return []

    rng = random.Random(seed)
    by_url: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for doc in articles:
        url = str(doc.get("url") or "").strip()
        headline = _clean_text(doc.get("headline") or doc.get("title"))
        if not url or not headline or url in by_url:
            continue
        by_url[url] = doc
        tickers = _extract_tickers(doc)
        primary = tickers[0] if tickers else "_UNTAGGED"
        buckets[primary].append(doc)

    # Shuffle within each ticker bucket deterministically and iterate rarest-first
    # so low-frequency tickers get represented before high-frequency ones repeat.
    for items in buckets.values():
        items.sort(key=lambda d: str(d.get("url") or ""))
        rng.shuffle(items)

    bucket_order = sorted(buckets.keys(), key=lambda k: (len(buckets[k]), k))
    selected: list[dict[str, Any]] = []
    selected_urls: set[str] = set()

    while len(selected) < n:
        progressed = False
        for key in bucket_order:
            bucket = buckets[key]
            while bucket:
                candidate = bucket.pop(0)
                c_url = str(candidate.get("url") or "").strip()
                if c_url not in selected_urls:
                    selected_urls.add(c_url)
                    selected.append(candidate)
                    progressed = True
                    break
            if len(selected) >= n:
                break
        if not progressed:
            break

    return selected


def build_eval_csv(
    output_path: Path = DEFAULT_EVAL_CSV,
    n: int = 40,
    seed: int = RANDOM_SEED,
    force: bool = False,
    mongo_collection: Any | None = None,
) -> dict[str, Any]:
    """Write stratified sample rows to `output_path` CSV."""
    if output_path.exists() and not force:
        with output_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            filled = sum(1 for row in reader if (row.get("query") or "").strip())
        if filled > 0:
            raise FileExistsError(
                f"{output_path} already contains {filled} hand-written queries; "
                "pass --force to overwrite."
            )

    col = mongo_collection if mongo_collection is not None else get_collection()
    docs = list(col.find({}))
    sampled = sample_stratified_articles(docs, n=n, seed=seed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for idx, doc in enumerate(sampled, start=1):
            url = str(doc.get("url") or "").strip()
            headline = _clean_text(doc.get("headline") or doc.get("title"))
            writer.writerow(
                {
                    "query_id": f"q{idx:02d}",
                    "source_url": url,
                    "draft_query": headline,
                    "query": "",
                    "relevant_urls": url,
                }
            )

    logger.info("Wrote %d stratified evaluation rows to %s", len(sampled), output_path)
    return {"output_path": str(output_path), "rows": len(sampled), "total_mongo": len(docs)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.make_eval_set",
        description="Create data/rag_eval/queries.csv from stratified MongoDB articles.",
    )
    parser.add_argument("--n", type=int, default=40, help="Target sample size (default: 40).")
    parser.add_argument("--output", type=Path, default=DEFAULT_EVAL_CSV, help="Output CSV path.")
    parser.add_argument("--force", action="store_true", help="Overwrite even if queries are filled.")
    args = parser.parse_args(argv)

    try:
        res = build_eval_csv(output_path=args.output, n=args.n, force=args.force)
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Evaluation CSV ready: %s (%d rows)", res["output_path"], res["rows"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
