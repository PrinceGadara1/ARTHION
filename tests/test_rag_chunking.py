"""
tests/test_rag_chunking.py

Unit tests for src/rag/chunking.py using a fake whitespace tokenizer and
synthetic articles — no network, no model download, no database access.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib

import pytest

from src.rag.chunking import (
    article_to_text,
    chunk_articles,
    chunk_text,
    make_chunk_records,
)


class FakeWhitespaceTokenizer:
    """Minimal reversible whitespace tokenizer for deterministic chunk tests."""

    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _synthetic_article(**overrides) -> dict:
    base = {
        "url": "https://example.com/news/reliance-q3",
        "source": "Moneycontrol",
        "headline": "Reliance posts strong Q3",
        "summary": "Refining and retail margins expanded.",
        "published_ist": "2026-12-09T10:00:00+05:30",
        "ticker": ["RELIANCE", "TCS"],
        "sentiment": {"finbert": {"score": 0.42}},
    }
    base.update(overrides)
    return base


def test_article_to_text_strips_html_and_collapses_whitespace():
    art = _synthetic_article(
        headline="  <b>Reliance</b> &amp;   TCS  ",
        summary="<p>Strong   growth<br/>in Q3.</p>",
    )
    assert article_to_text(art) == "Reliance & TCS. Strong growth in Q3."
    assert article_to_text({"headline": "Only headline", "summary": ""}) == "Only headline"
    assert article_to_text({"headline": "  ", "summary": "<p> </p>"}) == ""


def test_one_chunk_article_and_metadata_contract():
    tok = FakeWhitespaceTokenizer()
    # 01:30 IST on 2026-12-09 is 20:00 UTC on 2026-12-08
    art = _synthetic_article(published_ist="2026-12-09T01:30:00+05:30")
    records = make_chunk_records(art, tokenizer=tok, size=512, overlap=50)

    assert len(records) == 1
    rec = records[0]
    expected_prefix = hashlib.sha1(art["url"].encode("utf-8")).hexdigest()[:16]
    assert rec["id"] == f"{expected_prefix}:0"
    assert rec["document"] == "Reliance posts strong Q3. Refining and retail margins expanded."

    meta = rec["metadata"]
    assert meta["url"] == art["url"]
    assert meta["source"] == "Moneycontrol"
    assert meta["published_ts"] == int(datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc).timestamp())
    assert meta["published_date"] == 20261208
    assert meta["tickers_str"] == "|RELIANCE|TCS|"
    assert meta["tk_RELIANCE"] is True
    assert meta["tk_TCS"] is True
    assert meta["finbert_score"] == pytest.approx(0.42)
    assert meta["chunk_index"] == 0
    assert meta["n_chunks"] == 1
    for v in meta.values():
        assert isinstance(v, (str, int, float, bool))


def test_unscored_article_omits_finbert_score():
    tok = FakeWhitespaceTokenizer()
    art = _synthetic_article(sentiment=None, ticker=[])
    records = make_chunk_records(art, tokenizer=tok)

    assert len(records) == 1
    meta = records[0]["metadata"]
    assert "finbert_score" not in meta
    assert meta["tickers_str"] == ""


def test_1200_token_article_produces_3_chunks_with_overlap():
    tok = FakeWhitespaceTokenizer()
    tokens = [f"t{i}" for i in range(1200)]
    art = _synthetic_article(headline=" ".join(tokens), summary="")

    records = make_chunk_records(art, tokenizer=tok, size=512, overlap=50)
    assert len(records) == 3

    c0 = records[0]["document"].split()
    c1 = records[1]["document"].split()
    c2 = records[2]["document"].split()

    assert len(c0) == 512
    assert len(c1) == 512
    assert len(c2) == 276
    assert c0[-50:] == c1[:50]
    assert c1[-50:] == c2[:50]

    for idx, rec in enumerate(records):
        assert rec["metadata"]["chunk_index"] == idx
        assert rec["metadata"]["n_chunks"] == 3


def test_deterministic_ids_across_repeated_calls():
    tok = FakeWhitespaceTokenizer()
    tokens = [f"w{i}" for i in range(600)]
    art = _synthetic_article(headline=" ".join(tokens), summary="")

    first = make_chunk_records(art, tokenizer=tok, size=512, overlap=50)
    second = make_chunk_records(art, tokenizer=tok, size=512, overlap=50)
    assert [r["id"] for r in first] == [r["id"] for r in second]
    assert first == second


def test_skipped_article_counts():
    tok = FakeWhitespaceTokenizer()
    ist = timezone(timedelta(hours=5, minutes=30))
    batch = chunk_articles(
        [
            _synthetic_article(url="https://example.com/ok", published_ist=datetime(2026, 12, 9, 10, 0, tzinfo=ist)),
            _synthetic_article(url="https://example.com/empty", headline="", summary="  "),
            _synthetic_article(url="https://example.com/badts", published_ist="not-a-timestamp"),
            _synthetic_article(url="https://example.com/nots", published_ist=None, published_at=None),
            _synthetic_article(url=""),
        ],
        tokenizer=tok,
    )
    assert batch.total_articles == 5
    assert batch.chunked_articles == 1
    assert len(batch.records) == 1
    assert batch.skipped_empty_text == 1
    assert batch.skipped_bad_timestamp == 2
    assert batch.skipped_missing_url == 1


def test_naive_published_ist_raises_explicit_error():
    tok = FakeWhitespaceTokenizer()
    for bad_ts in ("2026-12-09 10:00:00", datetime(2026, 12, 9, 10, 0, 0)):
        art = _synthetic_article(published_ist=bad_ts)
        with pytest.raises(ValueError, match="timezone"):
            make_chunk_records(art, tokenizer=tok)


def test_overlap_gte_size_raises_with_both_numbers():
    tok = FakeWhitespaceTokenizer()
    with pytest.raises(ValueError) as exc_eq:
        chunk_text("hello world", tok, size=100, overlap=100)
    assert "100" in str(exc_eq.value)

    with pytest.raises(ValueError) as exc_gt:
        chunk_text("hello world", tok, size=100, overlap=150)
    assert "100" in str(exc_gt.value) and "150" in str(exc_gt.value)
