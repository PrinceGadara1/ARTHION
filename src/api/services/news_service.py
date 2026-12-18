"""
src/api/services/news_service.py

Service layer for recent ticker-tagged news articles and sentiment scores.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from src.api.schemas import (
    NewsArticleItem,
    NewsSentiment,
    StockNewsResponse,
    clean_str,
    coerce_optional_datetime,
    coerce_optional_float,
)
from src.database.data_store import DataStore

MAX_NEWS_LIMIT = 50
MAX_NEWS_DAYS = 30


def _extract_tickers(doc: dict[str, Any]) -> list[str]:
    raw = doc.get("tickers") if doc.get("tickers") is not None else doc.get("ticker")
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip().upper().removesuffix(".NS")
        return [cleaned] if cleaned else []
    if isinstance(raw, (list, tuple, set)):
        return [str(t).strip().upper().removesuffix(".NS") for t in raw if str(t).strip()]
    return []


def _extract_sentiment(doc: dict[str, Any]) -> NewsSentiment | None:
    raw_sent = doc.get("sentiment")
    if not isinstance(raw_sent, dict) or not raw_sent:
        return None

    finbert = raw_sent.get("finbert") if isinstance(raw_sent.get("finbert"), dict) else {}
    vader = raw_sent.get("vader") if isinstance(raw_sent.get("vader"), dict) else {}

    finbert_score = coerce_optional_float(finbert.get("score"))
    finbert_label = clean_str(finbert.get("label"))
    vader_compound = coerce_optional_float(vader.get("compound"))

    if finbert_score is None and finbert_label is None and vader_compound is None:
        return None

    return NewsSentiment(
        finbert_score=finbert_score,
        finbert_label=finbert_label,
        vader_compound=vader_compound,
    )


class NewsService:
    """Read-only business logic for ticker news retrieval and normalization."""

    def __init__(self, store: DataStore) -> None:
        self._store = store

    def get_recent_news(
        self,
        symbol: str,
        limit: int = 20,
        days: int = 7,
    ) -> StockNewsResponse:
        """
        Fetch recent news articles for ``symbol`` within ``days`` (max 30),
        capped at ``limit`` (max 50). Accepts both CONTEXT.md and MongoDB field shapes.
        """
        if limit < 1 or limit > MAX_NEWS_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_NEWS_LIMIT}, got {limit}")
        if days < 1 or days > MAX_NEWS_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_NEWS_DAYS}, got {days}")

        clean_sym = symbol.strip().upper().removesuffix(".NS")
        since = datetime.now(timezone.utc) - timedelta(days=days)
        docs = self._store.get_news_by_ticker(clean_sym, limit=limit, since=since)

        articles: list[NewsArticleItem] = []
        for doc in (docs or [])[:limit]:
            if not isinstance(doc, dict):
                continue
            headline = clean_str(doc.get("headline")) or clean_str(doc.get("title"))
            summary = (
                clean_str(doc.get("summary"))
                if doc.get("summary") is not None
                else clean_str(doc.get("content"))
            )
            raw_pub = (
                doc.get("published_ist")
                if doc.get("published_ist") is not None
                else doc.get("published_at")
            )
            articles.append(
                NewsArticleItem(
                    headline=headline,
                    summary=summary,
                    source=clean_str(doc.get("source")),
                    url=clean_str(doc.get("url")),
                    published_at=coerce_optional_datetime(raw_pub),
                    tickers=_extract_tickers(doc),
                    sentiment=_extract_sentiment(doc),
                )
            )

        return StockNewsResponse(symbol=clean_sym, count=len(articles), articles=articles)
