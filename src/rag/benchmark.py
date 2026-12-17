"""
src/rag/benchmark.py

Benchmark chunk size/overlap x text mode (headline_only vs headline+summary)
against filled queries in data/rag_eval/queries.csv using an in-memory
EphemeralClient index and writes reports/rag/retrieval_benchmark.md (Step 2.4-S4).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import chromadb

from config.settings import PROJECT_ROOT
from src.database.mongo_store import get_collection
from src.rag.chunking import (
    _clean_text,
    _extract_finbert_score,
    _extract_tickers,
    _parse_published_utc,
    article_to_text,
    chunk_text,
)
from src.rag.embedder import Embedder
from src.rag.vector_store import NewsVectorStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
DEFAULT_EVAL_CSV = PROJECT_ROOT / "data" / "rag_eval" / "queries.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "rag" / "retrieval_benchmark.md"

CHUNK_CONFIGS: tuple[tuple[int, int], ...] = ((128, 16), (256, 32), (512, 50))
TEXT_MODES: tuple[str, ...] = ("headline_only", "headline+summary")


@dataclass
class EvalQuery:
    """Single evaluated query row loaded from queries.csv."""

    query_id: str
    query: str
    relevant_urls: set[str]


@dataclass
class BenchmarkRow:
    """Aggregated retrieval metrics for one (chunk_size, overlap, text_mode) config."""

    chunk_size: int
    overlap: int
    text_mode: str
    n_chunks: int
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    median_latency_ms: float


def parse_relevant_urls(raw: str) -> set[str]:
    """Parse one or more relevant URLs separated by |, ;, comma, or whitespace."""
    if not raw or not raw.strip():
        return set()
    parts = [p.strip() for p in re.split(r"[|;\s,]+", raw.strip()) if p.strip()]
    return set(parts)


def load_eval_queries(csv_path: Path) -> tuple[list[EvalQuery], int]:
    """
    Load queries from CSV, skipping rows where `query` is empty.

    Returns (filled_queries, skipped_empty_count).
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Evaluation CSV not found at {csv_path}. Run `python -m src.rag.make_eval_set` first."
        )

    queries: list[EvalQuery] = []
    skipped_empty = 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            q_text = (row.get("query") or "").strip()
            if not q_text:
                skipped_empty += 1
                continue
            rel = parse_relevant_urls(row.get("relevant_urls") or row.get("source_url") or "")
            if not rel:
                skipped_empty += 1
                continue
            q_id = (row.get("query_id") or f"row_{idx}").strip()
            queries.append(EvalQuery(query_id=q_id, query=q_text, relevant_urls=rel))
    return queries, skipped_empty


def compute_query_metrics(
    ranked_urls: Sequence[str],
    relevant_urls: set[str],
) -> dict[str, float]:
    """Compute Recall@1, Recall@5, Recall@10, and MRR for a single ranked URL list."""
    if not relevant_urls:
        return {"recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0}

    n_rel = len(relevant_urls)
    r1 = len(set(ranked_urls[:1]) & relevant_urls) / n_rel
    r5 = len(set(ranked_urls[:5]) & relevant_urls) / n_rel
    r10 = len(set(ranked_urls[:10]) & relevant_urls) / n_rel

    mrr = 0.0
    for rank_idx, url in enumerate(ranked_urls[:10]):
        if url in relevant_urls:
            mrr = 1.0 / float(rank_idx + 1)
            break

    return {
        "recall_at_1": r1,
        "recall_at_5": r5,
        "recall_at_10": r10,
        "mrr": mrr,
    }


def _build_records_for_mode(
    articles: list[dict[str, Any]],
    tokenizer: Any,
    *,
    size: int,
    overlap: int,
    text_mode: str,
) -> list[dict[str, Any]]:
    """Build Chroma records from Mongo articles for either headline_only or headline+summary."""
    import hashlib

    records: list[dict[str, Any]] = []
    for doc in articles:
        url = str(doc.get("url") or "").strip()
        if not url:
            continue
        dt_utc = _parse_published_utc(doc)
        if dt_utc is None:
            continue

        if text_mode == "headline_only":
            text = _clean_text(doc.get("headline") or doc.get("title"))
        elif text_mode == "headline+summary":
            text = article_to_text(doc)
        else:
            raise ValueError(f"Unsupported text_mode={text_mode!r}")

        if not text:
            continue

        chunks = chunk_text(text, tokenizer=tokenizer, size=size, overlap=overlap)
        url_prefix = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
        tickers = _extract_tickers(doc)
        tickers_str = f"|{'|'.join(tickers)}|" if tickers else ""
        finbert_score = _extract_finbert_score(doc)
        published_ts = int(dt_utc.timestamp())
        published_date = int(dt_utc.strftime("%Y%m%d"))
        source = str(doc.get("source") or "").strip()

        for idx, chunk_doc in enumerate(chunks):
            meta: dict[str, str | int | float | bool] = {
                "url": url,
                "source": source,
                "published_ts": published_ts,
                "published_date": published_date,
                "tickers_str": tickers_str,
                "chunk_index": idx,
                "n_chunks": len(chunks),
            }
            for sym in tickers:
                meta[f"tk_{sym}"] = True
            if finbert_score is not None:
                meta["finbert_score"] = finbert_score
            records.append({"id": f"{url_prefix}:{idx}", "document": chunk_doc, "metadata": meta})
    return records


def _rank_unique_urls(store: NewsVectorStore, query_vec: Any, k: int = 10) -> list[str]:
    """Query store without as_of filter and return up to `k` deduplicated URLs in rank order."""
    if store.count() == 0 or k <= 0:
        return []
    raw = store.query(query_vec, n=max(3 * k, k), where=None, include=["metadatas", "distances"])
    metas = (raw.get("metadatas") or [[]])[0]
    urls: list[str] = []
    seen: set[str] = set()
    for meta in metas:
        url = str((meta or {}).get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        urls.append(url)
        if len(urls) >= k:
            break
    return urls


def _choose_winner(rows: list[BenchmarkRow]) -> tuple[BenchmarkRow, bool]:
    """
    Pick best config by (MRR, Recall@5, Recall@10) desc, breaking ties by cheapest
    (fewest chunks, larger chunk_size, headline_only). Returns (winner, all_tied).
    """
    metric_tuples = {
        (round(r.recall_at_1, 6), round(r.recall_at_5, 6), round(r.recall_at_10, 6), round(r.mrr, 6))
        for r in rows
    }
    all_tied = len(metric_tuples) == 1
    winner = max(
        rows,
        key=lambda r: (
            round(r.mrr, 6),
            round(r.recall_at_5, 6),
            round(r.recall_at_10, 6),
            -r.n_chunks,
            r.chunk_size,
            1 if r.text_mode == "headline_only" else 0,
        ),
    )
    return winner, all_tied


def format_benchmark_report(
    rows: list[BenchmarkRow],
    n_queries: int,
    skipped_empty: int,
    n_articles: int,
) -> str:
    """Format retrieval benchmark results as a Markdown report."""
    winner, all_tied = _choose_winner(rows)
    lines = [
        "# Retrieval Benchmark Report (Step 2.4-S4)",
        "",
        f"- **Generated (IST)**: {datetime.now(_IST).isoformat(timespec='seconds')}",
        f"- **Corpus articles**: {n_articles}",
        f"- **Evaluated queries**: {n_queries} (skipped empty rows: {skipped_empty})",
        "",
        "## Results Grid (k=10, no `as_of` filter)",
        "",
        "| Chunk Size | Overlap | Text Mode | Chunks | Recall@1 | Recall@5 | Recall@10 | MRR | Median Latency (ms) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.chunk_size} | {r.overlap} | `{r.text_mode}` | {r.n_chunks} | "
            f"{r.recall_at_1:.3f} | {r.recall_at_5:.3f} | {r.recall_at_10:.3f} | "
            f"{r.mrr:.3f} | {r.median_latency_ms:.1f} |"
        )

    lines.extend(["", "## Recommendation", ""])
    if all_tied:
        lines.append(
            f"- **All configurations tied** across Recall@1/5/10 and MRR on {n_queries} queries. "
            f"Recommended cheapest config: **`size={winner.chunk_size}, overlap={winner.overlap}, "
            f"text_mode={winner.text_mode}`** ({winner.n_chunks} chunks)."
        )
    else:
        lines.append(
            f"- **Winning config**: **`size={winner.chunk_size}, overlap={winner.overlap}, "
            f"text_mode={winner.text_mode}`** "
            f"(MRR={winner.mrr:.3f}, Recall@1={winner.recall_at_1:.3f}, "
            f"Recall@5={winner.recall_at_5:.3f}, Recall@10={winner.recall_at_10:.3f}, "
            f"based on {n_queries} queries)."
        )

    lines.extend([
        "",
        f"> **Noise note**: With {n_queries} queries (~25-40), metric differences under roughly "
        "`0.08` are within sampling noise and are not statistically significant. "
        "Settings in `config/settings.py` are not auto-modified — update them manually after reviewing this report.",
        "",
    ])
    return "\n".join(lines)


def run_benchmark(
    csv_path: Path = DEFAULT_EVAL_CSV,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    k: int = 10,
    articles: list[dict[str, Any]] | None = None,
    embedder: Embedder | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Run the 3x2 retrieval benchmark and write reports/rag/retrieval_benchmark.md."""
    queries, skipped_empty = load_eval_queries(csv_path)
    if not queries:
        raise ValueError(
            f"No filled queries found in {csv_path} (skipped {skipped_empty} empty rows). "
            "Fill the 'query' column before running benchmark."
        )

    docs = articles if articles is not None else list(get_collection().find({}))
    emb = embedder or Embedder()
    chroma_client = client or chromadb.EphemeralClient()

    rows: list[BenchmarkRow] = []
    for size, overlap in CHUNK_CONFIGS:
        for text_mode in TEXT_MODES:
            col_name = f"bench_{size}_{overlap}_{text_mode.replace('+', '_')}"
            store = NewsVectorStore(
                client=chroma_client,
                collection_name=col_name,
                embed_model=emb.model_name,
                rebuild=True,
            )
            try:
                records = _build_records_for_mode(
                    docs,
                    emb.tokenizer,
                    size=size,
                    overlap=overlap,
                    text_mode=text_mode,
                )
                if records:
                    vecs = emb.embed_documents([r["document"] for r in records], batch_size=32)
                    store.upsert_chunks(records, vecs)

                per_q_metrics: list[dict[str, float]] = []
                latencies_ms: list[float] = []
                for q in queries:
                    t0 = time.perf_counter()
                    q_vec = emb.embed_query(q.query)
                    ranked_urls = _rank_unique_urls(store, q_vec, k=k)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    per_q_metrics.append(compute_query_metrics(ranked_urls, q.relevant_urls))

                n_q = len(per_q_metrics)
                rows.append(
                    BenchmarkRow(
                        chunk_size=size,
                        overlap=overlap,
                        text_mode=text_mode,
                        n_chunks=len(records),
                        recall_at_1=sum(m["recall_at_1"] for m in per_q_metrics) / n_q,
                        recall_at_5=sum(m["recall_at_5"] for m in per_q_metrics) / n_q,
                        recall_at_10=sum(m["recall_at_10"] for m in per_q_metrics) / n_q,
                        mrr=sum(m["mrr"] for m in per_q_metrics) / n_q,
                        median_latency_ms=statistics.median(latencies_ms),
                    )
                )
            finally:
                try:
                    chroma_client.delete_collection(col_name)
                except Exception:
                    pass

    report_md = format_benchmark_report(rows, len(queries), skipped_empty, len(docs))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    winner, all_tied = _choose_winner(rows)
    logger.info(
        "Benchmark complete (%d queries, %d skipped) -> %s (winner=%dx%d %s, tied=%s)",
        len(queries),
        skipped_empty,
        report_path,
        winner.chunk_size,
        winner.overlap,
        winner.text_mode,
        all_tied,
    )
    return {
        "report_path": str(report_path),
        "n_queries": len(queries),
        "skipped_empty": skipped_empty,
        "all_tied": all_tied,
        "winner": winner,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.benchmark",
        description="Benchmark chunk size/overlap and text mode on queries.csv.",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_EVAL_CSV, help="Path to queries.csv.")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help="Report output path.")
    parser.add_argument("--k", type=int, default=10, help="Top-k cutoff (default: 10).")
    args = parser.parse_args(argv)

    try:
        res = run_benchmark(csv_path=args.csv, report_path=args.output, k=args.k)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    w = res["winner"]
    logger.info(
        "Winner: (%d, %d, %s) MRR=%.3f R@1=%.3f R@5=%.3f R@10=%.3f",
        w.chunk_size,
        w.overlap,
        w.text_mode,
        w.mrr,
        w.recall_at_1,
        w.recall_at_5,
        w.recall_at_10,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
