"""
tests/test_rag_benchmark.py

Unit tests for src/rag/benchmark.py and src/rag/make_eval_set.py using synthetic
rankings, CSVs, EphemeralClient, and a fake embedder — no network or model load.
"""

from __future__ import annotations

import csv
import hashlib

import chromadb
import numpy as np
import pytest

from src.rag.benchmark import (
    compute_query_metrics,
    load_eval_queries,
    run_benchmark,
)
from src.rag.make_eval_set import sample_stratified_articles


class FakeWhitespaceTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class FakeHashEmbedder:
    model_name = "fake-bench-v1"
    dim = 8

    def __init__(self) -> None:
        self.tokenizer = FakeWhitespaceTokenizer()

    def _vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
        v = np.array(
            [int.from_bytes(digest[i * 4 : (i + 1) * 4], "big") for i in range(self.dim)],
            dtype=np.float32,
        )
        v = v - v.mean()
        norm = float(np.linalg.norm(v))
        return (v / (norm if norm > 0 else 1.0)).astype(np.float32)

    def embed_documents(self, texts, batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


def test_metrics_on_handmade_ranking():
    # Relevant URL sits at rank 3 (0-indexed index 2)
    ranked = ["u1", "u2", "u3", "u4", "u5"]
    rel = {"u3"}
    m = compute_query_metrics(ranked, rel)
    assert m["recall_at_1"] == pytest.approx(0.0)
    assert m["recall_at_5"] == pytest.approx(1.0)
    assert m["recall_at_10"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx(1.0 / 3.0)

    # Multiple relevant URLs: 1 in top-1, 2 in top-5
    m2 = compute_query_metrics(["u3", "u9", "u4", "u5"], {"u3", "u5"})
    assert m2["recall_at_1"] == pytest.approx(0.5)
    assert m2["recall_at_5"] == pytest.approx(1.0)
    assert m2["mrr"] == pytest.approx(1.0)


def test_load_eval_queries_skips_and_counts_empty_rows(tmp_path):
    csv_path = tmp_path / "queries.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["query_id", "source_url", "draft_query", "query", "relevant_urls"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "query_id": "q01",
                "source_url": "https://example.com/1",
                "draft_query": "Headline 1",
                "query": "Paraphrased question one",
                "relevant_urls": "https://example.com/1|https://example.com/1b",
            }
        )
        writer.writerow(
            {
                "query_id": "q02",
                "source_url": "https://example.com/2",
                "draft_query": "Headline 2",
                "query": "   ",
                "relevant_urls": "https://example.com/2",
            }
        )
        writer.writerow(
            {
                "query_id": "q03",
                "source_url": "https://example.com/3",
                "draft_query": "Headline 3",
                "query": "",
                "relevant_urls": "https://example.com/3",
            }
        )

    queries, skipped = load_eval_queries(csv_path)
    assert skipped == 2
    assert len(queries) == 1
    assert queries[0].query_id == "q01"
    assert queries[0].relevant_urls == {"https://example.com/1", "https://example.com/1b"}


def test_run_benchmark_writes_report_and_skips_empty_queries(tmp_path):
    csv_path = tmp_path / "queries.csv"
    report_path = tmp_path / "retrieval_benchmark.md"
    articles = [
        {
            "url": "https://example.com/a1",
            "source": "ET",
            "headline": "Reliance refining margin query",
            "summary": "Details on refining.",
            "published_ist": "2026-12-09T10:00:00+05:30",
            "ticker": ["RELIANCE"],
        },
        {
            "url": "https://example.com/a2",
            "source": "MC",
            "headline": "TCS cloud contract query",
            "summary": "European deal.",
            "published_ist": "2026-12-09T11:00:00+05:30",
            "ticker": ["TCS"],
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["query_id", "source_url", "draft_query", "query", "relevant_urls"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "query_id": "q01",
                "source_url": "https://example.com/a1",
                "draft_query": "Reliance refining margin query",
                "query": "Reliance refining margin query",
                "relevant_urls": "https://example.com/a1",
            }
        )
        writer.writerow(
            {
                "query_id": "q02",
                "source_url": "https://example.com/a2",
                "draft_query": "TCS cloud contract query",
                "query": "",
                "relevant_urls": "https://example.com/a2",
            }
        )

    res = run_benchmark(
        csv_path=csv_path,
        report_path=report_path,
        articles=articles,
        embedder=FakeHashEmbedder(),
        client=chromadb.EphemeralClient(),
    )
    assert res["n_queries"] == 1
    assert res["skipped_empty"] == 1
    assert len(res["rows"]) == 6
    text = report_path.read_text(encoding="utf-8")
    assert "0.08" in text
    assert "headline_only" in text
    assert "headline+summary" in text


def test_stratified_sampling_covers_distinct_tickers():
    docs = [
        {"url": f"https://example.com/sbin-{i}", "headline": f"SBIN {i}", "ticker": ["SBIN"]}
        for i in range(10)
    ] + [
        {"url": "https://example.com/tcs-1", "headline": "TCS 1", "ticker": ["TCS"]},
        {"url": "https://example.com/infy-1", "headline": "INFY 1", "ticker": ["INFY"]},
    ]
    sampled = sample_stratified_articles(docs, n=3, seed=42)
    tickers = {_extract for d in sampled for _extract in d["ticker"]}
    assert tickers == {"SBIN", "TCS", "INFY"}
