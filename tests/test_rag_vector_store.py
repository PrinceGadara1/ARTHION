"""
tests/test_rag_vector_store.py

Unit tests for Embedder, NewsVectorStore, and index_news using a deterministic
hash-based fake embedder and chromadb.EphemeralClient — no network or model load.
"""

from __future__ import annotations

import hashlib

import chromadb
import numpy as np
import pytest

from src.rag.chunking import make_chunk_records
from src.rag.embedder import BGE_QUERY_INSTRUCTION, Embedder
from src.rag.index_news import index_news
from src.rag.vector_store import NewsVectorStore


class FakeWhitespaceTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class FakeHashEmbedder:
    """Deterministic hash -> L2-normalised float32 vector embedder."""

    def __init__(self, model_name: str = "fake-bge-v1", dim: int = 8) -> None:
        self.model_name = model_name
        self.dim = dim
        self.tokenizer = FakeWhitespaceTokenizer()
        self.embedded_doc_calls: list[list[str]] = []

    def _hash_vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = np.array(
            [int.from_bytes(digest[i * 4 : (i + 1) * 4], "big") for i in range(self.dim)],
            dtype=np.float32,
        )
        vals = vals - vals.mean()
        norm = float(np.linalg.norm(vals))
        return (vals / (norm if norm > 0 else 1.0)).astype(np.float32)

    def embed_documents(self, texts, batch_size: int = 32) -> np.ndarray:
        text_list = list(texts)
        self.embedded_doc_calls.append(text_list)
        if not text_list:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self._hash_vec(t) for t in text_list]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._hash_vec(f"{BGE_QUERY_INSTRUCTION}{query}")


class FakeMongoCollection:
    def __init__(self, docs: list[dict]) -> None:
        self._docs = docs

    def find(self, query: dict):
        return list(self._docs)


def _sample_article(idx: int, ticker: str = "RELIANCE") -> dict:
    return {
        "url": f"https://example.com/article-{idx}",
        "source": "Moneycontrol",
        "headline": f"{ticker} Q{idx} update",
        "summary": f"Earnings and margin summary number {idx}.",
        "published_ist": "2026-12-10T10:00:00+05:30",
        "ticker": [ticker],
        "sentiment": {"finbert": {"score": 0.25}},
    }


def test_embedder_applies_bge_prefix_only_to_queries():
    recorded_inputs: list[list[str]] = []

    class DummyST:
        tokenizer = FakeWhitespaceTokenizer()

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, texts, **kwargs):
            recorded_inputs.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    emb = Embedder(model_name="dummy/model")
    emb._model = DummyST()

    doc_vecs = emb.embed_documents(["Reliance profit rose"])
    q_vec = emb.embed_query("Reliance earnings")

    assert recorded_inputs[0] == ["Reliance profit rose"]
    assert recorded_inputs[1] == [f"{BGE_QUERY_INSTRUCTION}Reliance earnings"]
    assert doc_vecs.dtype == np.float32
    assert q_vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(doc_vecs[0]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)


def test_idempotent_upsert_in_vector_store():
    client = chromadb.EphemeralClient()
    emb = FakeHashEmbedder()
    store = NewsVectorStore(client=client, collection_name="test_idempotent", embed_model=emb.model_name, dim=emb.dim, rebuild=True)

    records = make_chunk_records(_sample_article(1), tokenizer=emb.tokenizer)
    vectors = emb.embed_documents([r["document"] for r in records])

    store.upsert_chunks(records, vectors)
    first_count = store.count()
    store.upsert_chunks(records, vectors)

    assert first_count == 1
    assert store.count() == 1
    fetched = store.get([records[0]["id"]])
    assert fetched["ids"] == [records[0]["id"]]
    assert fetched["metadatas"][0]["tk_RELIANCE"] is True


def test_model_mismatch_refusal_and_rebuild_recovery():
    client = chromadb.EphemeralClient()
    emb = FakeHashEmbedder(model_name="model-a", dim=8)
    store = NewsVectorStore(client=client, collection_name="test_mismatch", embed_model="model-a", dim=8, rebuild=True)
    records = make_chunk_records(_sample_article(1), tokenizer=emb.tokenizer)
    store.upsert_chunks(records, emb.embed_documents([r["document"] for r in records]))

    with pytest.raises(ValueError, match="--rebuild"):
        NewsVectorStore(client=client, collection_name="test_mismatch", embed_model="model-b")

    rebuilt = NewsVectorStore(
        client=client,
        collection_name="test_mismatch",
        embed_model="model-b",
        dim=8,
        rebuild=True,
    )
    assert rebuilt.count() == 0
    assert rebuilt.collection.metadata["embed_model"] == "model-b"


def test_query_returns_nearest_of_three_handmade_vectors():
    client = chromadb.EphemeralClient()
    store = NewsVectorStore(client=client, collection_name="test_query", embed_model="handmade", dim=3, rebuild=True)
    tok = FakeWhitespaceTokenizer()

    r1 = make_chunk_records(_sample_article(1, ticker="RELIANCE"), tok)[0]
    r2 = make_chunk_records(_sample_article(2, ticker="TCS"), tok)[0]
    r3 = make_chunk_records(_sample_article(3, ticker="INFY"), tok)[0]

    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    store.upsert_chunks([r1, r2, r3], vecs)

    q_near_2 = np.array([0.1, 0.99, 0.0], dtype=np.float32)
    q_near_2 /= np.linalg.norm(q_near_2)
    res = store.query(q_near_2, n=2)
    assert res["ids"][0][0] == r2["id"]

    filtered = store.query(q_near_2, n=3, where={"tk_INFY": True})
    assert filtered["ids"][0] == [r3["id"]]


def test_index_news_is_idempotent_across_runs():
    client = chromadb.EphemeralClient()
    emb = FakeHashEmbedder()
    store = NewsVectorStore(client=client, collection_name="test_idx", embed_model=emb.model_name, dim=emb.dim, rebuild=True)
    mongo = FakeMongoCollection(
        [
            _sample_article(1, ticker="RELIANCE"),
            _sample_article(2, ticker="TCS"),
            {"url": "https://example.com/empty", "headline": "", "summary": "", "published_ist": "2026-12-10T10:00:00+05:30"},
        ]
    )

    first = index_news(mongo_collection=mongo, vector_store=store, embedder=emb)
    assert first == {
        "articles": 3,
        "chunks_new": 2,
        "chunks_skipped": 0,
        "articles_skipped": 1,
    }
    assert store.count() == 2

    calls_before_second = len(emb.embedded_doc_calls)
    second = index_news(mongo_collection=mongo, vector_store=store, embedder=emb)
    assert second == {
        "articles": 3,
        "chunks_new": 0,
        "chunks_skipped": 2,
        "articles_skipped": 1,
    }
    assert store.count() == 2
    assert len(emb.embedded_doc_calls) == calls_before_second
