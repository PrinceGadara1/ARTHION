"""
tests/test_rag_retriever.py

Unit tests for src/rag/retriever.py using chromadb.EphemeralClient and a
deterministic fake embedder — no network, no real model weights, no API key.
"""

from __future__ import annotations

import hashlib

import chromadb
import numpy as np
import pytest

from src.rag.chunking import make_chunk_records
from src.rag.retriever import (
    resolve_query_tickers,
    search_news,
    validate_tickers,
)
from src.rag.vector_store import NewsVectorStore


class FakeWhitespaceTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class FakeKeywordEmbedder:
    """Deterministic unit-vector embedder keyed on semantic topic words."""

    model_name = "fake-retriever-v1"
    dim = 6

    def __init__(self) -> None:
        self.tokenizer = FakeWhitespaceTokenizer()

    def _vec(self, text: str) -> np.ndarray:
        low = text.lower()
        v = np.array(
            [
                1.0 if "adani" in low else 0.05,
                1.0 if ("tata" in low or "tcs" in low) else 0.05,
                1.0 if "hdfc" in low else 0.05,
                1.0 if ("probe" in low or "regulatory" in low) else 0.05,
                1.0 if ("cargo" in low or "port" in low) else 0.05,
                0.15 + (hashlib.sha256(low.encode()).digest()[0] / 2550.0),
            ],
            dtype=np.float32,
        )
        return (v / np.linalg.norm(v)).astype(np.float32)

    def embed_documents(self, texts, batch_size: int = 32) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


def _seed_store(collection_name: str) -> tuple[NewsVectorStore, FakeKeywordEmbedder]:
    client = chromadb.EphemeralClient()
    emb = FakeKeywordEmbedder()
    store = NewsVectorStore(
        client=client,
        collection_name=collection_name,
        embed_model=emb.model_name,
        dim=emb.dim,
        rebuild=True,
    )
    articles = [
        {
            "url": "https://example.com/adani-neg-recent",
            "source": "ET Markets",
            "headline": "Adani Enterprises faces regulatory probe",
            "summary": "Shares fell after compliance inquiry.",
            "published_ist": "2026-12-09T14:00:00+05:30",  # before 15:30 IST
            "ticker": ["ADANIENT"],
            "sentiment": {"finbert": {"score": -0.65}},
        },
        {
            "url": "https://example.com/adani-pos-recent",
            "source": "Moneycontrol",
            "headline": "Adani Ports cargo volume rises 18%",
            "summary": "Strong port throughput in Q3.",
            "published_ist": "2026-12-08T11:00:00+05:30",
            "ticker": ["ADANIPORTS"],
            "sentiment": {"finbert": {"score": 0.72}},
        },
        {
            "url": "https://example.com/adani-future",
            "source": "ET Markets",
            "headline": "Adani Enterprises next-day announcement",
            "summary": "Published after 15:30 cutoff.",
            "published_ist": "2026-12-09T16:00:00+05:30",  # AFTER 15:30 IST on 2026-12-09!
            "ticker": ["ADANIENT"],
            "sentiment": {"finbert": {"score": -0.80}},
        },
        {
            "url": "https://example.com/adani-old",
            "source": "Moneycontrol",
            "headline": "Adani older story outside 7d window",
            "summary": "Old news from November.",
            "published_ist": "2026-11-25T10:00:00+05:30",
            "ticker": ["ADANIENT"],
            "sentiment": {"finbert": {"score": -0.50}},
        },
        {
            "url": "https://example.com/tcs-neg",
            "source": "Business Standard",
            "headline": "TCS margin pressure on furloughs",
            "summary": "Q3 client spending muted.",
            "published_ist": "2026-12-09T10:00:00+05:30",
            "ticker": ["TCS"],
            "sentiment": {"finbert": {"score": -0.45}},
        },
    ]
    records = []
    for art in articles:
        records.extend(make_chunk_records(art, tokenizer=emb.tokenizer))
    vecs = emb.embed_documents([r["document"] for r in records])
    store.upsert_chunks(records, vecs)
    return store, emb


def test_date_window_and_lookahead_guard():
    store, emb = _seed_store("ret_window")

    # as_of='2026-12-09' => cutoff 15:30 IST excludes 16:00 IST future article,
    # and days=7 excludes 2026-11-25 article.
    hits = search_news(
        "Adani",
        as_of="2026-12-09",
        days=7,
        tickers=["ADANIENT", "ADANIPORTS"],
        store=store,
        embedder=emb,
    )
    urls = {h.url for h in hits}
    assert urls == {
        "https://example.com/adani-neg-recent",
        "https://example.com/adani-pos-recent",
    }

    # as_of earlier than every article -> 0 hits (strict no-look-ahead)
    none_hits = search_news("Adani", as_of="2020-01-01", days=7, store=store, embedder=emb)
    assert none_hits == []


def test_ticker_and_sentiment_filters():
    store, emb = _seed_store("ret_filters")

    neg_adani = search_news(
        "Adani news",
        as_of="2026-12-09",
        days=7,
        tickers=["ADANIENT", "ADANIPORTS"],
        max_finbert=-0.1,
        store=store,
        embedder=emb,
    )
    assert len(neg_adani) == 1
    assert neg_adani[0].url == "https://example.com/adani-neg-recent"
    assert neg_adani[0].finbert_score == pytest.approx(-0.65)

    pos_adani = search_news(
        "Adani news",
        as_of="2026-12-09",
        days=7,
        tickers=["ADANIENT", "ADANIPORTS"],
        min_finbert=0.1,
        store=store,
        embedder=emb,
    )
    assert [h.url for h in pos_adani] == ["https://example.com/adani-pos-recent"]


def test_dedupe_drops_same_url_and_near_identical_vectors():
    client = chromadb.EphemeralClient()
    emb = FakeKeywordEmbedder()
    store = NewsVectorStore(
        client=client,
        collection_name="ret_dedupe",
        embed_model=emb.model_name,
        dim=emb.dim,
        rebuild=True,
    )
    tok = emb.tokenizer
    long_words = [f"w{i}" for i in range(600)]
    multi_chunk_art = {
        "url": "https://example.com/multi",
        "source": "ET",
        "headline": "Adani expansion",
        "summary": " ".join(long_words),
        "published_ist": "2026-12-09T10:00:00+05:30",
        "ticker": ["ADANIENT"],
    }
    syndicated_copy = {
        "url": "https://mirror.example.com/adani-copy",
        "source": "Mirror",
        "headline": "Adani expansion syndicated copy",
        "summary": "Exact same cosine embedding.",
        "published_ist": "2026-12-09T10:05:00+05:30",
        "ticker": ["ADANIENT"],
    }
    distinct_art = {
        "url": "https://example.com/tcs-distinct",
        "source": "BS",
        "headline": "TCS wins cloud deal",
        "summary": "Different embedding direction.",
        "published_ist": "2026-12-09T11:00:00+05:30",
        "ticker": ["TCS"],
    }

    recs_multi = make_chunk_records(multi_chunk_art, tok, size=512, overlap=50)
    rec_copy = make_chunk_records(syndicated_copy, tok)[0]
    rec_distinct = make_chunk_records(distinct_art, tok)[0]
    all_recs = recs_multi + [rec_copy, rec_distinct]

    v_adani = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_copy = np.array([0.999, 0.04, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # cos > 0.99
    v_copy /= np.linalg.norm(v_copy)
    v_tcs = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vecs = np.stack([v_adani for _ in recs_multi] + [v_copy, v_tcs])
    store.upsert_chunks(all_recs, vecs)

    deduped = search_news("Adani", as_of="2026-12-09", days=7, k=5, dedupe=True, store=store, embedder=emb)
    # Two chunks of multi share URL (deduped) AND copy has cosine > 0.95 (deduped)
    assert len(deduped) == 2
    assert deduped[1].url == "https://example.com/tcs-distinct"

    raw = search_news("Adani", as_of="2026-12-09", days=7, k=5, dedupe=False, store=store, embedder=emb)
    assert len(raw) == 4


def test_resolve_query_tickers_and_unknown_ticker_error():
    assert resolve_query_tickers("negative news about Adani Group") == ["ADANIENT", "ADANIPORTS"]
    assert resolve_query_tickers("Tata Group outlook") == [
        "TATACONSUM",
        "TATASTEEL",
        "TCS",
        "TITAN",
        "TMPV",
    ]
    assert resolve_query_tickers("HDFC outlook") == ["HDFCBANK", "HDFCLIFE"]
    assert resolve_query_tickers("HDFC Bank Q3 results") == ["HDFCBANK"]

    with pytest.raises(ValueError, match="RELIANCE"):
        validate_tickers(["NOTASYMBOL"])

    store, emb = _seed_store("ret_unknown")
    with pytest.raises(ValueError, match="Valid tickers"):
        search_news("test", as_of="2026-12-09", tickers=["NOTASYMBOL"], store=store, embedder=emb)
