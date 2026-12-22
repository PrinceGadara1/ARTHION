"""
src/database/data_store.py

Unified DataStore facade coordinating TimescaleDB (PostgreSQL),
MongoDB (news articles), and Redis (price cache).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    or_,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.engine import Engine

from src.database import mongo_store, postgres, redis_cache
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataStore:
    """
    Unified storage facade over TimescaleDB, MongoDB, and Redis.
    Provides context-manager support and reuses the existing connection pool.
    """

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine or postgres.get_engine()
        self._metadata = MetaData()

        self._ohlcv_table = Table(
            "ohlcv",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("timestamp", DateTime(timezone=True), primary_key=True),
            Column("open", Numeric),
            Column("high", Numeric),
            Column("low", Numeric),
            Column("close", Numeric),
            Column("volume", BigInteger),
            Column("vwap", Numeric),
        )

        self._fundamentals_table = Table(
            "fundamentals",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("pe_ratio", Numeric),
            Column("pb_ratio", Numeric),
            Column("market_cap", Numeric),
            Column("roe", Numeric),
            Column("debt_equity", Numeric),
            Column("revenue_growth", Numeric),
            Column("updated_at", DateTime(timezone=True)),
        )

        self._indicators_table = Table(
            "technical_indicators",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("timestamp", DateTime(timezone=True), primary_key=True),
            Column("sma_20", Numeric),
            Column("sma_50", Numeric),
            Column("sma_200", Numeric),
            Column("rsi_14", Numeric),
            Column("macd", Numeric),
            Column("macd_signal", Numeric),
            Column("macd_hist", Numeric),
            Column("bb_upper", Numeric),
            Column("bb_middle", Numeric),
            Column("bb_lower", Numeric),
        )

        self._daily_sentiment_table = Table(
            "daily_sentiment",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("trade_date", Date, primary_key=True),
            Column("finbert_score", Numeric),
            Column("vader_score", Numeric),
            Column("n_articles", Integer),
            Column("computed_at", DateTime(timezone=True)),
        )

        self._price_predictions_table = Table(
            "price_predictions",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("trade_date", Date, primary_key=True),
            Column("model_name", String, primary_key=True),
            Column("horizon_days", Integer, primary_key=True),
            Column("prob_up", Numeric),
            Column("pred_return", Numeric),
            Column("model_version", String),
            Column("created_at", DateTime(timezone=True)),
        )

        self._fii_dii_flows_table = Table(
            "fii_dii_flows",
            self._metadata,
            Column("trade_date", Date, primary_key=True),
            Column("fii_buy", Numeric),
            Column("fii_sell", Numeric),
            Column("fii_net", Numeric),
            Column("dii_buy", Numeric),
            Column("dii_sell", Numeric),
            Column("dii_net", Numeric),
            Column("source", String),
            Column("loaded_at", DateTime(timezone=True)),
        )

        self._trading_signals_table = Table(
            "trading_signals",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("trade_date", Date, primary_key=True),
            Column("horizon_days", Integer, primary_key=True),
            Column("signal", String),
            Column("confidence", Numeric),
            Column("p_sell", Numeric),
            Column("p_hold", Numeric),
            Column("p_buy", Numeric),
            Column("risk_score", Numeric),
            Column("risk_rating", String),
            Column("drivers", JSONB),
            Column("explanation", String),
            Column("model_version", String),
            Column("created_at", DateTime(timezone=True)),
        )

        self._stock_analysis_table = Table(
            "stock_analysis",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("trade_date", Date, primary_key=True),
            Column("prompt_version", String, primary_key=True),
            Column("model", String),
            Column("status", String),
            Column("stance", String),
            Column("confidence_pct", Numeric),
            Column("macro_context", String),
            Column("company_developments", String),
            Column("risk_adjusted_view", String),
            Column("key_risks", JSONB),
            Column("cited_articles", JSONB),
            Column("disclaimer", String),
            Column("input_hash", String),
            Column("tokens_in", Integer),
            Column("tokens_out", Integer),
            Column("errors", JSONB),
            Column("created_at", DateTime(timezone=True)),
        )

        self._macro_daily_table = Table(
            "macro_daily",
            self._metadata,
            Column("series", String, primary_key=True),
            Column("trade_date", Date, primary_key=True),
            Column("close", Numeric),
            Column("loaded_at", DateTime(timezone=True)),
        )

        self._nifty_predictions_table = Table(
            "nifty_predictions",
            self._metadata,
            Column("trade_date", Date, primary_key=True),
            Column("prob_up", Numeric),
            Column("prob_std", Numeric),
            Column("direction", String),
            Column("confidence", Numeric),
            Column("drivers", JSONB),
            Column("narrative", JSONB),
            Column("model_version", String),
            Column("created_at", DateTime(timezone=True)),
        )

        self._users_table = Table(
            "users",
            self._metadata,
            Column("id", BigInteger, primary_key=True, autoincrement=True),
            Column("email", String, nullable=False, unique=True),
            Column("password_hash", String, nullable=False),
            Column("tier", String, nullable=False),
            Column("is_active", Boolean, nullable=False),
            Column("created_at", DateTime(timezone=True), nullable=False),
        )

        self._watchlist_items_table = Table(
            "watchlist_items",
            self._metadata,
            Column(
                "user_id",
                BigInteger,
                ForeignKey("users.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            Column("symbol", String, primary_key=True),
            Column("added_at", DateTime(timezone=True), nullable=False),
        )

        self._price_alerts_table = Table(
            "price_alerts",
            self._metadata,
            Column("id", BigInteger, primary_key=True, autoincrement=True),
            Column(
                "user_id",
                BigInteger,
                ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            Column("symbol", String, nullable=False),
            Column("direction", String, nullable=False),
            Column("target_price", Numeric, nullable=False),
            Column("status", String, nullable=False),
            Column("attempts", Integer, nullable=False),
            Column("created_at", DateTime(timezone=True), nullable=False),
            Column("triggered_at", DateTime(timezone=True)),
            Column("triggered_price", Numeric),
        )

        self._push_subscriptions_table = Table(
            "push_subscriptions",
            self._metadata,
            Column("id", BigInteger, primary_key=True, autoincrement=True),
            Column(
                "user_id",
                BigInteger,
                ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            Column("endpoint", String, nullable=False, unique=True),
            Column("p256dh", String, nullable=False),
            Column("auth", String, nullable=False),
            Column("user_agent", String),
            Column("created_at", DateTime(timezone=True), nullable=False),
            Column("last_success_at", DateTime(timezone=True)),
        )

    def close(self) -> None:
        """
        Dispose the connection pool and close client sockets.
        """
        if self._engine is not None:
            try:
                self._engine.dispose()
                logger.info("Disposed SQLAlchemy engine connection pool")
            except Exception as exc:
                logger.warning("Error disposing SQLAlchemy engine: %s", exc)

    def __enter__(self) -> DataStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    # -------------------------------------------------------------------------
    # Shared Postgres Write Helper
    # -------------------------------------------------------------------------
    def _execute_chunked_pg_write(
        self,
        table: Table,
        records: list[dict[str, Any]],
        index_elements: list[str],
        update_cols: list[str] | None,
        chunk_size: int,
        conflict_where: Callable[[Any], Any] | None = None,
    ) -> int:
        """
        Execute chunked PostgreSQL INSERT with ON CONFLICT DO NOTHING or DO UPDATE.
        """
        total_rows = 0
        with self._engine.begin() as conn:
            for i in range(0, len(records), chunk_size):
                chunk = records[i : i + chunk_size]
                stmt = pg_insert(table).values(chunk)
                if update_cols is not None:
                    on_conflict_kwargs: dict[str, Any] = {
                        "index_elements": index_elements,
                        "set_": {col: getattr(stmt.excluded, col) for col in update_cols},
                    }
                    if conflict_where is not None:
                        on_conflict_kwargs["where"] = conflict_where(stmt)
                    stmt = stmt.on_conflict_do_update(**on_conflict_kwargs)
                else:
                    stmt = stmt.on_conflict_do_nothing(index_elements=index_elements)
                res = conn.execute(stmt)
                total_rows += res.rowcount
        return total_rows

    def _write_ohlcv(self, df: pd.DataFrame, *, upsert: bool) -> int:
        """Clean OHLCV DataFrame and write to TimescaleDB (insert or upsert)."""
        if df is None or df.empty:
            return 0

        required_cols = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], utc=True)
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()

        if "vwap" not in df_clean.columns:
            df_clean["vwap"] = None

        if upsert:
            # ON CONFLICT DO UPDATE rejects duplicate keys within a single INSERT batch
            df_clean = df_clean.drop_duplicates(subset=["symbol", "timestamp"], keep="last")

        cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]
        records = df_clean[cols].to_dict(orient="records")

        # Convert NaN values to None for clean SQL NULL insertion
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        update_cols = ["open", "high", "low", "close", "volume", "vwap"] if upsert else None
        # Chunk to stay well under Postgres 65,535 bind parameter limit (8 cols * 5000 = 40,000)
        total_written = self._execute_chunked_pg_write(
            table=self._ohlcv_table,
            records=records,
            index_elements=["symbol", "timestamp"],
            update_cols=update_cols,
            chunk_size=5000,
        )

        op_name = "upsert_ohlcv" if upsert else "insert_ohlcv"
        logger.info(
            "%s: wrote %d rows out of %d attempted",
            op_name,
            total_written,
            len(records),
        )
        return total_written

    # -------------------------------------------------------------------------
    # OHLCV Operations (TimescaleDB)
    # -------------------------------------------------------------------------
    def insert_ohlcv(self, df: pd.DataFrame) -> int:
        """
        Insert OHLCV records into TimescaleDB in a single batched statement.
        Uses ON CONFLICT (symbol, timestamp) DO NOTHING to deduplicate.
        Normalises all timestamps to tz-aware UTC.

        Args:
            df: pandas DataFrame containing symbol, timestamp, open, high, low,
                close, volume, and optional vwap columns.

        Returns:
            Number of rows actually inserted into the database.
        """
        return self._write_ohlcv(df, upsert=False)

    def upsert_ohlcv(self, df: pd.DataFrame) -> int:
        """
        Upsert OHLCV records into TimescaleDB in batched statements.
        Uses ON CONFLICT (symbol, timestamp) DO UPDATE for idempotent pipeline loads.
        Normalises all timestamps to tz-aware UTC.

        Args:
            df: pandas DataFrame containing symbol, timestamp, open, high, low,
                close, volume, and optional vwap columns.

        Returns:
            Number of rows upserted.
        """
        return self._write_ohlcv(df, upsert=True)

    def get_ohlcv(
        self,
        symbols: str | list[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV records for one or more symbols from TimescaleDB.
        Constructs strictly parameterized SQL without string interpolation.
        Results are ordered by symbol, timestamp.

        Args:
            symbols: Single ticker string or list of tickers.
            start: Optional start timestamp filter (inclusive).
            end: Optional end timestamp filter (inclusive).

        Returns:
            pandas DataFrame containing matching records.
        """
        if isinstance(symbols, str):
            sym_list = [symbols.strip().upper()]
        elif isinstance(symbols, (list, tuple, set)):
            sym_list = [str(s).strip().upper() for s in symbols if str(s).strip()]
        else:
            sym_list = []

        cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]
        if not sym_list:
            return pd.DataFrame(columns=cols)

        query_parts = [
            "SELECT symbol, timestamp, open, high, low, close, volume, vwap",
            "FROM ohlcv",
            "WHERE symbol = ANY(:symbols)",
        ]
        params: dict[str, Any] = {"symbols": sym_list}

        if start is not None:
            query_parts.append("AND timestamp >= :start")
            params["start"] = pd.to_datetime(start, utc=True).to_pydatetime()

        if end is not None:
            query_parts.append("AND timestamp <= :end")
            params["end"] = pd.to_datetime(end, utc=True).to_pydatetime()

        query_parts.append("ORDER BY symbol, timestamp")
        stmt = text(" ".join(query_parts))

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)

        return df

    def get_recent_ohlcv(self, symbol: str, limit: int) -> pd.DataFrame:
        """
        Fetch up to the latest ``limit`` OHLCV bars for a single symbol,
        ordered ascending by ``timestamp``.
        """
        cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]
        if symbol is None or not str(symbol).strip() or int(limit) <= 0:
            return pd.DataFrame(columns=cols)
        clean_sym = self._clean_symbol_filter(str(symbol))
        if not clean_sym:
            return pd.DataFrame(columns=cols)

        stmt = text(
            """
            SELECT symbol, timestamp, open, high, low, close, volume, vwap
            FROM (
                SELECT symbol, timestamp, open, high, low, close, volume, vwap
                FROM ohlcv
                WHERE symbol = :symbol
                ORDER BY timestamp DESC
                LIMIT :limit
            ) AS recent
            ORDER BY timestamp ASC
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params={"symbol": clean_sym, "limit": int(limit)})

        return df

    # -------------------------------------------------------------------------
    # Price Cache (Cache-Aside via Redis + TimescaleDB)
    # -------------------------------------------------------------------------
    def get_latest_price(self, symbol: str) -> float | None:
        """
        Retrieve latest price using the cache-aside pattern:
        1. Check Redis cache first.
        2. On cache miss, fetch latest close from ohlcv in PostgreSQL.
        3. If found in database, populate Redis and return it.
        4. If not found in database or error, return None.

        Args:
            symbol: Stock symbol.

        Returns:
            Latest price as float, or None if unavailable.
        """
        clean_symbol = symbol.strip().upper()

        # Step 1: Check cache
        cached_price = redis_cache.get_price(clean_symbol)
        if cached_price is not None:
            logger.debug("Cache-aside hit for %s: %s", clean_symbol, cached_price)
            return cached_price

        logger.debug("Cache-aside miss for %s; reading from database", clean_symbol)

        # Step 2: Read latest close from ohlcv
        query = text("""
            SELECT close
            FROM ohlcv
            WHERE symbol = :symbol
            ORDER BY timestamp DESC
            LIMIT 1;
        """)

        with self._engine.connect() as conn:
            val = conn.execute(query, {"symbol": clean_symbol}).scalar()

        if val is not None:
            price = float(val)
            # Step 3: Populate Redis cache
            redis_cache.set_price(clean_symbol, price)
            return price

        return None

    def set_price(
        self,
        symbol: str,
        price: float | int | str,
        ttl: int | None = None,
    ) -> bool | None:
        """
        Cache latest price for a stock symbol in Redis (key: price:{SYMBOL}).

        Args:
            symbol: Stock symbol.
            price: Latest close price.
            ttl: Optional TTL in seconds (defaults to redis_cache PRICE_TTL_SECONDS).

        Returns:
            True on success, None if Redis is unreachable/errored.
        """
        return redis_cache.set_price(symbol, price, ttl=ttl)

    def set_index_value(
        self,
        value: float | int | str,
        ttl: int | None = None,
    ) -> bool | None:
        """
        Cache NIFTY 50 index value in Redis (key: index:NIFTY50).

        Args:
            value: Index close value.
            ttl: Optional TTL in seconds (defaults to redis_cache INDEX_TTL_SECONDS).

        Returns:
            True on success, None if Redis is unreachable/errored.
        """
        return redis_cache.set_index_value(value, ttl=ttl)

    # -------------------------------------------------------------------------
    # News Articles (MongoDB)
    # -------------------------------------------------------------------------
    def insert_news(self, articles: list[dict[str, Any]]) -> int:
        """
        Insert news articles into MongoDB, delegating to mongo_store.

        Args:
            articles: List of article dicts.

        Returns:
            Number of newly inserted/upserted articles.
        """
        return mongo_store.insert_articles(articles)

    def get_news_by_ticker(
        self,
        ticker: str,
        limit: int = 50,
        since: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve news articles mentioning a ticker, sorted by published_at DESC.
        Delegates to mongo_store.

        Args:
            ticker: Stock symbol (e.g. 'RELIANCE').
            limit: Maximum number of articles to return.
            since: Optional cutoff datetime (UTC).

        Returns:
            List of matching article documents.
        """
        return mongo_store.find_by_ticker(ticker=ticker, limit=limit, since=since)

    # -------------------------------------------------------------------------
    # Table Extras (Fundamentals & Technical Indicators)
    # -------------------------------------------------------------------------
    def upsert_fundamentals(self, rows: list[dict[str, Any]] | pd.DataFrame) -> int:
        """
        Upsert fundamental metrics for stock symbols.
        Executes ON CONFLICT (symbol) DO UPDATE with the latest values.

        Args:
            rows: List of dictionaries or DataFrame containing symbol and metrics.

        Returns:
            Number of rows upserted.
        """
        if rows is None:
            return 0

        if isinstance(rows, pd.DataFrame):
            if rows.empty:
                return 0
            df_rows = rows.copy()
            if "updated_at" in df_rows.columns:
                df_rows["updated_at"] = pd.to_datetime(df_rows["updated_at"], utc=True)
            else:
                df_rows["updated_at"] = datetime.now(timezone.utc)
            raw_records = df_rows.to_dict(orient="records")
        elif isinstance(rows, list):
            if not rows:
                return 0
            raw_records = [dict(r) for r in rows]
            for r in raw_records:
                if "updated_at" in r and r["updated_at"] is not None:
                    r["updated_at"] = pd.to_datetime(r["updated_at"], utc=True).to_pydatetime()
                else:
                    r["updated_at"] = datetime.now(timezone.utc)
        else:
            return 0

        cleaned_records: list[dict[str, Any]] = []
        for r in raw_records:
            sym = r.get("symbol")
            if not sym or pd.isna(sym):
                continue
            cleaned_sym = str(sym).strip().upper()
            row_dict = {
                "symbol": cleaned_sym,
                "pe_ratio": r.get("pe_ratio") if not pd.isna(r.get("pe_ratio")) else None,
                "pb_ratio": r.get("pb_ratio") if not pd.isna(r.get("pb_ratio")) else None,
                "market_cap": r.get("market_cap") if not pd.isna(r.get("market_cap")) else None,
                "roe": r.get("roe") if not pd.isna(r.get("roe")) else None,
                "debt_equity": r.get("debt_equity") if not pd.isna(r.get("debt_equity")) else None,
                "revenue_growth": (
                    r.get("revenue_growth")
                    if not pd.isna(r.get("revenue_growth"))
                    else None
                ),
                "updated_at": r.get("updated_at") or datetime.now(timezone.utc),
            }
            cleaned_records.append(row_dict)

        if not cleaned_records:
            return 0

        stmt = pg_insert(self._fundamentals_table).values(cleaned_records)
        update_dict = {
            col: getattr(stmt.excluded, col)
            for col in [
                "pe_ratio",
                "pb_ratio",
                "market_cap",
                "roe",
                "debt_equity",
                "revenue_growth",
                "updated_at",
            ]
        }
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol"],
            set_=update_dict,
        )

        with self._engine.begin() as conn:
            res = conn.execute(stmt)
            inserted_count = res.rowcount

        logger.info("upsert_fundamentals: upserted %d rows", inserted_count)
        return inserted_count

    def _write_indicators(self, df: pd.DataFrame, *, upsert: bool) -> int:
        """Clean technical indicators DataFrame and write to TimescaleDB (insert or upsert)."""
        if df is None or df.empty:
            return 0

        required_cols = {"symbol", "timestamp"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], utc=True)
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()

        value_cols = [
            "sma_20",
            "sma_50",
            "sma_200",
            "rsi_14",
            "macd",
            "macd_signal",
            "macd_hist",
            "bb_upper",
            "bb_middle",
            "bb_lower",
        ]
        indicator_cols = ["symbol", "timestamp", *value_cols]

        for col in indicator_cols:
            if col not in df_clean.columns:
                df_clean[col] = None

        if upsert:
            # ON CONFLICT DO UPDATE rejects duplicate keys within a single INSERT batch
            df_clean = df_clean.drop_duplicates(subset=["symbol", "timestamp"], keep="last")

        records = df_clean[indicator_cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        update_cols = value_cols if upsert else None
        # Chunk to stay under Postgres bind parameter limit (12 cols * 4000 = 48,000)
        total_written = self._execute_chunked_pg_write(
            table=self._indicators_table,
            records=records,
            index_elements=["symbol", "timestamp"],
            update_cols=update_cols,
            chunk_size=4000,
        )

        op_name = "upsert_indicators" if upsert else "insert_indicators"
        logger.info(
            "%s: wrote %d rows out of %d attempted",
            op_name,
            total_written,
            len(records),
        )
        return total_written

    def insert_indicators(self, df: pd.DataFrame) -> int:
        """
        Insert technical indicator series into TimescaleDB.
        Uses ON CONFLICT (symbol, timestamp) DO NOTHING.
        Normalises timestamps to tz-aware UTC.

        Args:
            df: DataFrame containing symbol, timestamp, and indicator values.

        Returns:
            Number of rows actually inserted.
        """
        return self._write_indicators(df, upsert=False)

    def upsert_indicators(self, df: pd.DataFrame) -> int:
        """
        Upsert technical indicator series into TimescaleDB.
        Uses ON CONFLICT (symbol, timestamp) DO UPDATE for idempotent pipeline loads.
        Normalises timestamps to tz-aware UTC.

        Args:
            df: DataFrame containing symbol, timestamp, and indicator values.

        Returns:
            Number of rows upserted.
        """
        return self._write_indicators(df, upsert=True)

    def upsert_daily_sentiment(self, df: pd.DataFrame) -> int:
        """
        Upsert daily aggregated sentiment scores into TimescaleDB.
        Uses ON CONFLICT (symbol, trade_date) DO UPDATE for idempotent pipeline loads.

        Args:
            df: DataFrame containing symbol, trade_date, finbert_score,
                vader_score, n_articles, and optional computed_at columns.

        Returns:
            Number of rows upserted.
        """
        if df is None or df.empty:
            return 0

        required_cols = {"symbol", "trade_date", "n_articles"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()
        df_clean["trade_date"] = pd.to_datetime(df_clean["trade_date"]).dt.date

        for col in ("finbert_score", "vader_score"):
            if col not in df_clean.columns:
                df_clean[col] = None

        if "computed_at" in df_clean.columns:
            df_clean["computed_at"] = pd.to_datetime(df_clean["computed_at"], utc=True)
        else:
            df_clean["computed_at"] = datetime.now(timezone.utc)

        df_clean = df_clean.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

        cols = [
            "symbol",
            "trade_date",
            "finbert_score",
            "vader_score",
            "n_articles",
            "computed_at",
        ]
        records = df_clean[cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None
            if r["n_articles"] is not None:
                r["n_articles"] = int(r["n_articles"])

        total_written = self._execute_chunked_pg_write(
            table=self._daily_sentiment_table,
            records=records,
            index_elements=["symbol", "trade_date"],
            update_cols=["finbert_score", "vader_score", "n_articles", "computed_at"],
            chunk_size=5000,
        )
        logger.info(
            "upsert_daily_sentiment: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_daily_sentiment(
        self,
        symbol: str | None = None,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """
        Fetch daily_sentiment rows from TimescaleDB ordered by symbol and trade_date.
        When ``symbol`` is None, returns rows for all symbols in a single query.
        """
        cols = [
            "symbol",
            "trade_date",
            "finbert_score",
            "vader_score",
            "n_articles",
            "computed_at",
        ]
        where_clauses: list[str] = []
        params: dict[str, Any] = {}

        if symbol is not None:
            clean_sym = symbol.strip().upper()
            if clean_sym.endswith((".NS", ".BO")):
                clean_sym = clean_sym[:-3]
            if not clean_sym:
                return pd.DataFrame(columns=cols)
            where_clauses.append("symbol = :symbol")
            params["symbol"] = clean_sym

        if start is not None:
            where_clauses.append("trade_date >= :start")
            params["start"] = pd.to_datetime(start).date()

        if end is not None:
            where_clauses.append("trade_date <= :end")
            params["end"] = pd.to_datetime(end).date()

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        stmt = text(
            f"""
            SELECT symbol, trade_date, finbert_score, vader_score, n_articles, computed_at
            FROM daily_sentiment
            {where_sql}
            ORDER BY symbol, trade_date
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    def upsert_predictions(self, df: pd.DataFrame) -> int:
        """
        Upsert model price predictions into TimescaleDB.
        Uses ON CONFLICT (symbol, trade_date, model_name, horizon_days) DO UPDATE
        for idempotent daily inference loads.
        """
        if df is None or df.empty:
            return 0

        required_cols = {
            "symbol",
            "trade_date",
            "model_name",
            "horizon_days",
            "prob_up",
            "pred_return",
            "model_version",
        }
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()
        df_clean["trade_date"] = pd.to_datetime(df_clean["trade_date"]).dt.date
        df_clean["model_name"] = df_clean["model_name"].astype(str).str.strip()
        df_clean["horizon_days"] = df_clean["horizon_days"].astype(int)
        df_clean["model_version"] = df_clean["model_version"].astype(str).str.strip()

        if "created_at" in df_clean.columns:
            df_clean["created_at"] = pd.to_datetime(df_clean["created_at"], utc=True)
        else:
            df_clean["created_at"] = datetime.now(timezone.utc)

        df_clean = df_clean.drop_duplicates(
            subset=["symbol", "trade_date", "model_name", "horizon_days"],
            keep="last",
        )

        cols = [
            "symbol",
            "trade_date",
            "model_name",
            "horizon_days",
            "prob_up",
            "pred_return",
            "model_version",
            "created_at",
        ]
        records = df_clean[cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None
            if r["horizon_days"] is not None:
                r["horizon_days"] = int(r["horizon_days"])

        total_written = self._execute_chunked_pg_write(
            table=self._price_predictions_table,
            records=records,
            index_elements=["symbol", "trade_date", "model_name", "horizon_days"],
            update_cols=["prob_up", "pred_return", "model_version", "created_at"],
            chunk_size=5000,
        )
        logger.info(
            "upsert_predictions: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_latest_predictions(
        self,
        symbol: str | None = None,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """
        Fetch the latest trade_date prediction per (symbol, model_name, horizon_days)
        from price_predictions, optionally filtered by symbol and/or model_name.
        """
        where_clauses: list[str] = []
        params: dict[str, Any] = {}

        if symbol is not None and symbol.strip():
            clean_sym = symbol.strip().upper()
            if clean_sym.endswith((".NS", ".BO")):
                clean_sym = clean_sym[:-3]
            where_clauses.append("symbol = :symbol")
            params["symbol"] = clean_sym

        if model_name is not None and model_name.strip():
            where_clauses.append("model_name = :model_name")
            params["model_name"] = model_name.strip()

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        stmt = text(
            f"""
            SELECT DISTINCT ON (symbol, model_name, horizon_days)
                symbol,
                trade_date,
                model_name,
                horizon_days,
                prob_up,
                pred_return,
                model_version,
                created_at
            FROM price_predictions
            {where_sql}
            ORDER BY symbol, model_name, horizon_days, trade_date DESC
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # FII/DII Cash-Market Flows (TimescaleDB)
    # -------------------------------------------------------------------------
    def upsert_fii_dii(self, df: pd.DataFrame) -> int:
        """
        Upsert daily FII/DII cash-market flows (Rs crore) into TimescaleDB.
        Uses ON CONFLICT (trade_date) DO UPDATE for idempotent loads.
        """
        if df is None or df.empty:
            return 0

        if "trade_date" not in df.columns:
            raise ValueError("DataFrame missing required column: 'trade_date'")

        df_clean = df.copy()
        df_clean["trade_date"] = pd.to_datetime(df_clean["trade_date"]).dt.date

        num_cols = ["fii_buy", "fii_sell", "fii_net", "dii_buy", "dii_sell", "dii_net"]
        for col in num_cols:
            if col not in df_clean.columns:
                df_clean[col] = None
            else:
                df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

        if "source" not in df_clean.columns:
            df_clean["source"] = None

        if "loaded_at" in df_clean.columns:
            df_clean["loaded_at"] = pd.to_datetime(df_clean["loaded_at"], utc=True)
        else:
            df_clean["loaded_at"] = datetime.now(timezone.utc)

        df_clean = df_clean.drop_duplicates(subset=["trade_date"], keep="last")

        cols = [
            "trade_date",
            "fii_buy",
            "fii_sell",
            "fii_net",
            "dii_buy",
            "dii_sell",
            "dii_net",
            "source",
            "loaded_at",
        ]
        records = df_clean[cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        total_written = self._execute_chunked_pg_write(
            table=self._fii_dii_flows_table,
            records=records,
            index_elements=["trade_date"],
            update_cols=[
                "fii_buy",
                "fii_sell",
                "fii_net",
                "dii_buy",
                "dii_sell",
                "dii_net",
                "source",
                "loaded_at",
            ],
            chunk_size=5000,
        )
        logger.info(
            "upsert_fii_dii: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_fii_dii(
        self,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """
        Fetch daily FII/DII flows from TimescaleDB ordered by trade_date.
        """
        query_parts = [
            "SELECT trade_date, fii_buy, fii_sell, fii_net, dii_buy, dii_sell, dii_net, source, loaded_at",
            "FROM fii_dii_flows",
        ]
        where_clauses: list[str] = []
        params: dict[str, Any] = {}

        if start is not None:
            where_clauses.append("trade_date >= :start")
            params["start"] = pd.to_datetime(start).date()

        if end is not None:
            where_clauses.append("trade_date <= :end")
            params["end"] = pd.to_datetime(end).date()

        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("ORDER BY trade_date")

        stmt = text(" ".join(query_parts))
        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # Trading Signals (Step 2.3-S9, TimescaleDB)
    # -------------------------------------------------------------------------
    def upsert_signals(self, df: pd.DataFrame) -> int:
        """
        Upsert daily trading signals, risk ratings, and SHAP drivers into TimescaleDB.
        Uses ON CONFLICT (symbol, trade_date, horizon_days) DO UPDATE for idempotent loads.
        """
        if df is None or df.empty:
            return 0

        required_cols = {
            "symbol",
            "trade_date",
            "horizon_days",
            "signal",
            "confidence",
            "p_sell",
            "p_hold",
            "p_buy",
            "risk_rating",
            "model_version",
        }
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()
        df_clean["trade_date"] = pd.to_datetime(df_clean["trade_date"]).dt.date
        df_clean["horizon_days"] = df_clean["horizon_days"].astype(int)
        df_clean["signal"] = df_clean["signal"].astype(str).str.strip().str.upper()
        df_clean["risk_rating"] = df_clean["risk_rating"].astype(str).str.strip()
        df_clean["model_version"] = df_clean["model_version"].astype(str).str.strip()

        for col in ("risk_score", "drivers", "explanation"):
            if col not in df_clean.columns:
                df_clean[col] = None

        if "created_at" in df_clean.columns:
            df_clean["created_at"] = pd.to_datetime(df_clean["created_at"], utc=True)
        else:
            df_clean["created_at"] = datetime.now(timezone.utc)

        df_clean = df_clean.drop_duplicates(
            subset=["symbol", "trade_date", "horizon_days"],
            keep="last",
        )

        cols = [
            "symbol",
            "trade_date",
            "horizon_days",
            "signal",
            "confidence",
            "p_sell",
            "p_hold",
            "p_buy",
            "risk_score",
            "risk_rating",
            "drivers",
            "explanation",
            "model_version",
            "created_at",
        ]
        records = df_clean[cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if not isinstance(v, (list, dict)) and pd.isna(v):
                    r[k] = None
            if r["horizon_days"] is not None:
                r["horizon_days"] = int(r["horizon_days"])

        total_written = self._execute_chunked_pg_write(
            table=self._trading_signals_table,
            records=records,
            index_elements=["symbol", "trade_date", "horizon_days"],
            update_cols=[
                "signal",
                "confidence",
                "p_sell",
                "p_hold",
                "p_buy",
                "risk_score",
                "risk_rating",
                "drivers",
                "explanation",
                "model_version",
                "created_at",
            ],
            chunk_size=3000,
        )
        logger.info(
            "upsert_signals: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        """
        Fetch the latest trade_date signal per (symbol, horizon_days) from
        trading_signals, optionally filtered by symbol.
        """
        where_sql = ""
        params: dict[str, Any] = {}
        if symbol is not None and symbol.strip():
            clean_sym = symbol.strip().upper()
            if clean_sym.endswith((".NS", ".BO")):
                clean_sym = clean_sym[:-3]
            where_sql = "WHERE symbol = :symbol"
            params["symbol"] = clean_sym

        stmt = text(
            f"""
            SELECT DISTINCT ON (symbol, horizon_days)
                symbol,
                trade_date,
                horizon_days,
                signal,
                confidence,
                p_sell,
                p_hold,
                p_buy,
                risk_score,
                risk_rating,
                drivers,
                explanation,
                model_version,
                created_at
            FROM trading_signals
            {where_sql}
            ORDER BY symbol, horizon_days, trade_date DESC
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # Stock Analysis (Step 2.4-S7, TimescaleDB)
    # -------------------------------------------------------------------------
    def upsert_analysis(
        self,
        row: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> int:
        """
        Upsert one or more stock_analysis rows into TimescaleDB.
        Uses ON CONFLICT (symbol, trade_date, prompt_version) DO UPDATE while
        protecting existing status='ok' rows from being overwritten by non-ok
        (failed/skipped) rows.
        """
        if row is None:
            return 0

        if isinstance(row, dict):
            raw_records = [dict(row)]
        elif isinstance(row, list):
            if not row:
                return 0
            raw_records = [dict(r) for r in row]
        elif isinstance(row, pd.DataFrame):
            if row.empty:
                return 0
            raw_records = row.to_dict(orient="records")
        else:
            raise TypeError(f"Unsupported row type for upsert_analysis: {type(row).__name__}")

        cols = [
            "symbol",
            "trade_date",
            "prompt_version",
            "model",
            "status",
            "stance",
            "confidence_pct",
            "macro_context",
            "company_developments",
            "risk_adjusted_view",
            "key_risks",
            "cited_articles",
            "disclaimer",
            "input_hash",
            "tokens_in",
            "tokens_out",
            "errors",
            "created_at",
        ]
        deduped: dict[tuple[str, Any, str], dict[str, Any]] = {}
        for raw in raw_records:
            for req in ("symbol", "trade_date", "prompt_version", "status"):
                if req not in raw or raw[req] is None:
                    raise ValueError(f"Analysis row missing required field: {req!r}")
            clean_sym = str(raw["symbol"]).strip().upper()
            if clean_sym.endswith((".NS", ".BO")):
                clean_sym = clean_sym[:-3]

            rec: dict[str, Any] = {c: raw.get(c) for c in cols}
            rec["symbol"] = clean_sym
            rec["trade_date"] = pd.to_datetime(raw["trade_date"]).date()
            rec["prompt_version"] = str(raw["prompt_version"]).strip()
            rec["status"] = str(raw["status"]).strip().lower()
            rec["created_at"] = (
                pd.to_datetime(raw["created_at"], utc=True).to_pydatetime()
                if raw.get("created_at") is not None
                else datetime.now(timezone.utc)
            )
            for int_col in ("tokens_in", "tokens_out"):
                if rec[int_col] is not None:
                    rec[int_col] = int(rec[int_col])
            for k, v in rec.items():
                if not isinstance(v, (list, dict)) and pd.isna(v):
                    rec[k] = None

            key = (rec["symbol"], rec["trade_date"], rec["prompt_version"])
            existing = deduped.get(key)
            if existing is None or existing["status"] != "ok" or rec["status"] == "ok":
                deduped[key] = rec

        records = list(deduped.values())
        update_cols = [c for c in cols if c not in ("symbol", "trade_date", "prompt_version")]
        total_written = self._execute_chunked_pg_write(
            table=self._stock_analysis_table,
            records=records,
            index_elements=["symbol", "trade_date", "prompt_version"],
            update_cols=update_cols,
            chunk_size=1000,
            conflict_where=lambda stmt: or_(
                self._stock_analysis_table.c.status != "ok",
                stmt.excluded.status == "ok",
            ),
        )
        logger.info(
            "upsert_analysis: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    _ANALYSIS_COLUMNS = (
        "symbol",
        "trade_date",
        "prompt_version",
        "model",
        "status",
        "stance",
        "confidence_pct",
        "macro_context",
        "company_developments",
        "risk_adjusted_view",
        "key_risks",
        "cited_articles",
        "disclaimer",
        "input_hash",
        "tokens_in",
        "tokens_out",
        "errors",
        "created_at",
    )

    @staticmethod
    def _coerce_trade_date(trade_date: str | date | datetime | None) -> date | None:
        """Parse a trade_date input into a ``date`` or return ``None`` if invalid/missing."""
        if trade_date is None or trade_date is pd.NaT:
            return None
        try:
            if pd.isna(trade_date):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(trade_date, datetime):
            return trade_date.date()
        if isinstance(trade_date, date):
            return trade_date
        raw_date = str(trade_date).strip()
        if not raw_date:
            return None
        ts = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.date()

    def _query_latest_analysis(
        self,
        symbol: str | None = None,
        *,
        status: str | None = None,
    ) -> pd.DataFrame:
        """
        Query the latest stock_analysis row per symbol (newest trade_date, then
        newest created_at), optionally filtered by symbol and/or status.
        """
        conditions: list[str] = []
        params: dict[str, Any] = {}
        if symbol is not None and symbol.strip():
            conditions.append("symbol = :symbol")
            params["symbol"] = self._clean_symbol_filter(symbol)

        if status is not None:
            conditions.append("status = :status")
            params["status"] = status

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        cols_sql = ",\n                ".join(self._ANALYSIS_COLUMNS)
        stmt = text(
            f"""
            SELECT DISTINCT ON (symbol)
                {cols_sql}
            FROM stock_analysis
            {where_sql}
            ORDER BY symbol, trade_date DESC, created_at DESC
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    def get_analysis(
        self,
        symbol: str,
        trade_date: str | date | datetime,
        prompt_version: str | None = None,
    ) -> pd.DataFrame:
        """
        Fetch the exact ``stock_analysis`` row for ``(symbol, trade_date)`` and
        optional ``prompt_version``.
        """
        cols = list(self._ANALYSIS_COLUMNS)
        if symbol is None or not str(symbol).strip():
            return pd.DataFrame(columns=cols)
        clean_sym = self._clean_symbol_filter(str(symbol))
        if not clean_sym:
            return pd.DataFrame(columns=cols)

        parsed_date = self._coerce_trade_date(trade_date)
        if parsed_date is None:
            return pd.DataFrame(columns=cols)

        conditions = ["symbol = :symbol", "trade_date = :trade_date"]
        params: dict[str, Any] = {
            "symbol": clean_sym,
            "trade_date": parsed_date,
        }
        if prompt_version is not None and str(prompt_version).strip():
            conditions.append("prompt_version = :prompt_version")
            params["prompt_version"] = str(prompt_version).strip()

        cols_sql = ",\n                ".join(self._ANALYSIS_COLUMNS)
        stmt = text(
            f"""
            SELECT
                {cols_sql}
            FROM stock_analysis
            WHERE {' AND '.join(conditions)}
            ORDER BY created_at DESC NULLS LAST, prompt_version DESC
            LIMIT 1
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    def get_latest_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        """
        Fetch the latest trade_date stock_analysis row per symbol regardless of
        status (for status-agnostic inspection), optionally filtered by symbol.
        """
        return self._query_latest_analysis(symbol=symbol)

    def get_latest_ok_analysis(self, symbol: str | None = None) -> pd.DataFrame:
        """
        Fetch the latest valid (status='ok') stock_analysis row per symbol,
        ordered by newest trade_date then newest created_at.
        """
        return self._query_latest_analysis(symbol=symbol, status="ok")

    # -------------------------------------------------------------------------
    # Macro Daily Series (Step 2.4-S8, TimescaleDB)
    # -------------------------------------------------------------------------
    def upsert_macro(self, df: pd.DataFrame) -> int:
        """
        Upsert daily macro series closes into TimescaleDB.
        Uses ON CONFLICT (series, trade_date) DO UPDATE. Never forward-fills.
        """
        if df is None or df.empty:
            return 0

        required_cols = {"series", "trade_date", "close"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["series"] = df_clean["series"].astype(str).str.strip().str.upper()
        df_clean["trade_date"] = pd.to_datetime(df_clean["trade_date"]).dt.date
        df_clean["close"] = pd.to_numeric(df_clean["close"], errors="coerce")
        df_clean = df_clean.dropna(subset=["series", "trade_date", "close"])
        if df_clean.empty:
            return 0

        if "loaded_at" in df_clean.columns:
            df_clean["loaded_at"] = pd.to_datetime(df_clean["loaded_at"], utc=True)
        else:
            df_clean["loaded_at"] = datetime.now(timezone.utc)

        df_clean = df_clean.drop_duplicates(subset=["series", "trade_date"], keep="last")
        cols = ["series", "trade_date", "close", "loaded_at"]
        records = df_clean[cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        total_written = self._execute_chunked_pg_write(
            table=self._macro_daily_table,
            records=records,
            index_elements=["series", "trade_date"],
            update_cols=["close", "loaded_at"],
            chunk_size=5000,
        )
        logger.info(
            "upsert_macro: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_macro(
        self,
        series: str | list[str] | tuple[str, ...] | set[str] | None = None,
        start: str | date | None = None,
        end: str | date | None = None,
    ) -> pd.DataFrame:
        """
        Fetch macro_daily rows from TimescaleDB ordered by series, trade_date.
        """
        query_parts = [
            "SELECT series, trade_date, close, loaded_at",
            "FROM macro_daily",
        ]
        where_clauses: list[str] = []
        params: dict[str, Any] = {}

        if series is not None:
            if isinstance(series, str):
                series_list = [series.strip().upper()] if series.strip() else []
            else:
                series_list = [str(s).strip().upper() for s in series if str(s).strip()]
            if not series_list:
                return pd.DataFrame(columns=["series", "trade_date", "close", "loaded_at"])
            where_clauses.append("series = ANY(:series)")
            params["series"] = series_list

        if start is not None:
            where_clauses.append("trade_date >= :start")
            params["start"] = pd.to_datetime(start).date()

        if end is not None:
            where_clauses.append("trade_date <= :end")
            params["end"] = pd.to_datetime(end).date()

        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("ORDER BY series, trade_date")

        stmt = text(" ".join(query_parts))
        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # NIFTY Predictions (Step 2.4-S9, TimescaleDB)
    # -------------------------------------------------------------------------
    def upsert_nifty_prediction(
        self,
        row: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    ) -> int:
        """
        Upsert one or more NIFTY next-day direction predictions into TimescaleDB.
        Uses ON CONFLICT (trade_date) DO UPDATE.
        """
        if row is None:
            return 0

        if isinstance(row, dict):
            raw_records = [dict(row)]
        elif isinstance(row, list):
            if not row:
                return 0
            raw_records = [dict(r) for r in row]
        elif isinstance(row, pd.DataFrame):
            if row.empty:
                return 0
            raw_records = row.to_dict(orient="records")
        else:
            raise TypeError(
                f"Unsupported row type for upsert_nifty_prediction: {type(row).__name__}"
            )

        cols = [
            "trade_date",
            "prob_up",
            "prob_std",
            "direction",
            "confidence",
            "drivers",
            "narrative",
            "model_version",
            "created_at",
        ]
        records: list[dict[str, Any]] = []
        for raw in raw_records:
            for req in ("trade_date", "prob_up", "prob_std", "direction", "confidence", "model_version"):
                if req not in raw or raw[req] is None:
                    raise ValueError(f"NIFTY prediction row missing required field: {req!r}")
            rec: dict[str, Any] = {c: raw.get(c) for c in cols}
            rec["trade_date"] = pd.to_datetime(raw["trade_date"]).date()
            rec["prob_up"] = float(raw["prob_up"])
            rec["prob_std"] = float(raw["prob_std"])
            rec["direction"] = str(raw["direction"]).strip().upper()
            rec["confidence"] = float(raw["confidence"])
            rec["model_version"] = str(raw["model_version"]).strip()
            rec["created_at"] = (
                pd.to_datetime(raw["created_at"], utc=True).to_pydatetime()
                if raw.get("created_at") is not None
                else datetime.now(timezone.utc)
            )
            for k, v in rec.items():
                if not isinstance(v, (list, dict)) and pd.isna(v):
                    rec[k] = None
            records.append(rec)

        update_cols = [c for c in cols if c != "trade_date"]
        total_written = self._execute_chunked_pg_write(
            table=self._nifty_predictions_table,
            records=records,
            index_elements=["trade_date"],
            update_cols=update_cols,
            chunk_size=1000,
        )
        logger.info(
            "upsert_nifty_prediction: wrote %d rows out of %d attempted",
            total_written,
            len(records),
        )
        return total_written

    def get_latest_nifty_prediction(
        self,
        trade_date: str | date | None = None,
    ) -> pd.DataFrame:
        """
        Fetch NIFTY prediction(s) from TimescaleDB: exact `trade_date` if given,
        otherwise the most recent row by `trade_date DESC`.
        """
        params: dict[str, Any] = {}
        if trade_date is not None:
            where_sql = "WHERE trade_date = :trade_date"
            params["trade_date"] = pd.to_datetime(trade_date).date()
            limit_sql = ""
        else:
            where_sql = ""
            limit_sql = "LIMIT 1"

        stmt = text(
            f"""
            SELECT trade_date, prob_up, prob_std, direction, confidence,
                   drivers, narrative, model_version, created_at
            FROM nifty_predictions
            {where_sql}
            ORDER BY trade_date DESC
            {limit_sql}
            """
        )
        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # Read-Only API Getters (Step 3.1, TimescaleDB)
    # -------------------------------------------------------------------------
    @staticmethod
    def _clean_symbol_filter(symbol: str) -> str:
        clean_sym = symbol.strip().upper()
        if clean_sym.endswith((".NS", ".BO")):
            clean_sym = clean_sym[:-3]
        return clean_sym

    def get_latest_closes(
        self,
        symbols: str | list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> pd.DataFrame:
        """
        Fetch the latest close, previous close, and IST trade_date per symbol
        from ohlcv in a single SQL query (no per-symbol loops).
        """
        cols = ["symbol", "trade_date", "close", "prev_close"]
        where_sql = ""
        params: dict[str, Any] = {}

        if symbols is not None:
            if isinstance(symbols, str):
                sym_list = [self._clean_symbol_filter(symbols)] if symbols.strip() else []
            else:
                sym_list = [
                    self._clean_symbol_filter(str(s))
                    for s in symbols
                    if str(s).strip()
                ]
            if not sym_list:
                return pd.DataFrame(columns=cols)
            where_sql = "WHERE symbol = ANY(:symbols)"
            params["symbols"] = sym_list

        stmt = text(
            f"""
            WITH ranked AS (
                SELECT
                    symbol,
                    (timestamp AT TIME ZONE 'Asia/Kolkata')::date AS trade_date,
                    close,
                    LAG(close) OVER (PARTITION BY symbol ORDER BY timestamp) AS prev_close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY timestamp DESC) AS rn
                FROM ohlcv
                {where_sql}
            )
            SELECT symbol, trade_date, close, prev_close
            FROM ranked
            WHERE rn = 1
            ORDER BY symbol
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    def get_fundamentals(self, symbol: str | None = None) -> pd.DataFrame:
        """
        Fetch fundamentals rows from TimescaleDB in a single SQL query,
        optionally filtered by symbol.
        """
        where_sql = ""
        params: dict[str, Any] = {}
        if symbol is not None and symbol.strip():
            where_sql = "WHERE symbol = :symbol"
            params["symbol"] = self._clean_symbol_filter(symbol)

        stmt = text(
            f"""
            SELECT symbol, pe_ratio, pb_ratio, market_cap, roe, debt_equity, revenue_growth, updated_at
            FROM fundamentals
            {where_sql}
            ORDER BY symbol
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    def get_latest_market_caps(self) -> dict[str, float]:
        """
        Fetch latest positive, finite market_cap values from fundamentals
        as a ``{SYMBOL: float}`` mapping in a single SQL query.
        """
        stmt = text(
            """
            SELECT symbol, market_cap
            FROM fundamentals
            WHERE market_cap IS NOT NULL
            """
        )
        result: dict[str, float] = {}
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()
        for sym, cap in rows:
            if sym is None or cap is None:
                continue
            clean_sym = self._clean_symbol_filter(str(sym))
            if not clean_sym:
                continue
            try:
                val = float(cap)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val > 0.0:
                result[clean_sym] = val
        return result

    def get_latest_indicators(self, symbol: str | None = None) -> pd.DataFrame:
        """
        Fetch the latest technical_indicators row per symbol from TimescaleDB
        in a single SQL query, optionally filtered by symbol.
        """
        where_sql = ""
        params: dict[str, Any] = {}
        if symbol is not None and symbol.strip():
            where_sql = "WHERE symbol = :symbol"
            params["symbol"] = self._clean_symbol_filter(symbol)

        stmt = text(
            f"""
            SELECT DISTINCT ON (symbol)
                symbol,
                timestamp,
                sma_20,
                sma_50,
                sma_200,
                rsi_14,
                macd,
                macd_signal,
                macd_hist,
                bb_upper,
                bb_middle,
                bb_lower
            FROM technical_indicators
            {where_sql}
            ORDER BY symbol, timestamp DESC
            """
        )

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)
        return df

    # -------------------------------------------------------------------------
    # Users (Step 3.2, PostgreSQL)
    # -------------------------------------------------------------------------
    @staticmethod
    def _normalize_email(email: str) -> str:
        return str(email).strip().lower()

    def create_user(self, email: str, password_hash: str) -> dict[str, Any] | None:
        """
        Insert a new user row with email normalized to lowercase.
        Returns the created user dict, or None if the email already exists.
        """
        clean_email = self._normalize_email(email)
        if not clean_email:
            raise ValueError("email must not be empty")
        if not password_hash:
            raise ValueError("password_hash must not be empty")

        stmt = (
            pg_insert(self._users_table)
            .values(email=clean_email, password_hash=password_hash)
            .on_conflict_do_nothing(index_elements=["email"])
            .returning(*self._users_table.c)
        )
        with self._engine.begin() as conn:
            row = conn.execute(stmt).mappings().first()

        if row is None:
            logger.debug("create_user: duplicate email skipped (%s)", clean_email)
            return None
        user = dict(row)
        logger.info("create_user: created user id=%s email=%s", user["id"], clean_email)
        return user

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Fetch a single user row by email (lowercased), or None if not found."""
        clean_email = self._normalize_email(email)
        if not clean_email:
            return None

        stmt = text(
            """
            SELECT id, email, password_hash, tier, is_active, created_at
            FROM users
            WHERE email = :email
            """
        )
        with self._engine.connect() as conn:
            row = conn.execute(stmt, {"email": clean_email}).mappings().first()
        return dict(row) if row is not None else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        """Fetch a single user row by primary key id, or None if not found."""
        stmt = text(
            """
            SELECT id, email, password_hash, tier, is_active, created_at
            FROM users
            WHERE id = :user_id
            """
        )
        with self._engine.connect() as conn:
            row = conn.execute(stmt, {"user_id": int(user_id)}).mappings().first()
        return dict(row) if row is not None else None

    def set_user_tier(self, email: str, tier: str) -> bool:
        """
        Update a user's tier ('free' or 'premium').
        Returns True if a user row was updated, False if no such user exists.
        """
        clean_email = self._normalize_email(email)
        clean_tier = str(tier).strip().lower()
        if clean_tier not in ("free", "premium"):
            raise ValueError(f"Invalid tier {tier!r}; expected 'free' or 'premium'")
        if not clean_email:
            return False

        stmt = text(
            """
            UPDATE users
            SET tier = :tier
            WHERE email = :email
            """
        )
        with self._engine.begin() as conn:
            res = conn.execute(stmt, {"tier": clean_tier, "email": clean_email})
        updated = res.rowcount > 0
        logger.info(
            "set_user_tier: email=%s tier=%s updated=%s",
            clean_email,
            clean_tier,
            updated,
        )
        return updated

    # -------------------------------------------------------------------------
    # Watchlist Methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _normalize_watchlist_symbol(symbol: str) -> str:
        return str(symbol).strip().upper().removesuffix(".NS")

    def get_watchlist(self, user_id: int) -> list[dict[str, Any]]:
        """Fetch all watchlist rows for ``user_id`` ordered by added time then symbol."""
        stmt = text(
            """
            SELECT symbol, added_at
            FROM watchlist_items
            WHERE user_id = :user_id
            ORDER BY added_at ASC, symbol ASC
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt, {"user_id": int(user_id)}).mappings().all()
        return [{"symbol": row["symbol"], "added_at": row["added_at"]} for row in rows]

    def add_watchlist_item(self, user_id: int, symbol: str) -> bool:
        """
        Idempotently insert ``(user_id, symbol)`` into ``watchlist_items``.
        Returns True if newly inserted, False if it already existed.
        """
        clean_symbol = self._normalize_watchlist_symbol(symbol)
        if not clean_symbol:
            raise ValueError("symbol must not be empty")

        stmt = (
            pg_insert(self._watchlist_items_table)
            .values(user_id=int(user_id), symbol=clean_symbol)
            .on_conflict_do_nothing(index_elements=["user_id", "symbol"])
            .returning(self._watchlist_items_table.c.symbol)
        )
        with self._engine.begin() as conn:
            row = conn.execute(stmt).first()

        created = row is not None
        logger.debug(
            "add_watchlist_item: user_id=%s symbol=%s created=%s",
            user_id,
            clean_symbol,
            created,
        )
        return created

    def remove_watchlist_item(self, user_id: int, symbol: str) -> bool:
        """
        Delete ``(user_id, symbol)`` from ``watchlist_items``.
        Returns True if a row was deleted, False if absent.
        """
        clean_symbol = self._normalize_watchlist_symbol(symbol)
        if not clean_symbol:
            return False

        stmt = text(
            """
            DELETE FROM watchlist_items
            WHERE user_id = :user_id AND symbol = :symbol
            """
        )
        with self._engine.begin() as conn:
            res = conn.execute(
                stmt,
                {"user_id": int(user_id), "symbol": clean_symbol},
            )
        removed = res.rowcount > 0
        logger.debug(
            "remove_watchlist_item: user_id=%s symbol=%s removed=%s",
            user_id,
            clean_symbol,
            removed,
        )
        return removed

    # -------------------------------------------------------------------------
    # Price Alert Methods
    # -------------------------------------------------------------------------

    def list_alerts(self, user_id: int) -> list[dict[str, Any]]:
        """List all price alerts owned by ``user_id``, newest first."""
        stmt = text(
            """
            SELECT id, user_id, symbol, direction, target_price, status, attempts,
                   created_at, triggered_at, triggered_price
            FROM price_alerts
            WHERE user_id = :user_id
            ORDER BY created_at DESC, id DESC
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt, {"user_id": int(user_id)}).mappings().all()
        return [dict(row) for row in rows]

    def list_active_alerts(self) -> list[dict[str, Any]]:
        """List all currently active price alerts across users, grouped by symbol order."""
        stmt = text(
            """
            SELECT id, user_id, symbol, direction, target_price, status, attempts,
                   created_at, triggered_at, triggered_price
            FROM price_alerts
            WHERE status = 'active'
            ORDER BY symbol ASC, id ASC
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [dict(row) for row in rows]

    def claim_alert(
        self,
        alert_id: int,
        triggered_price: float,
        triggered_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        """
        Atomically claim an active alert (compare-and-set on ``status = 'active'``).
        Returns the claimed row if this caller won the race, else ``None``.
        """
        stmt = text(
            """
            UPDATE price_alerts
            SET status = 'triggered',
                triggered_at = COALESCE(:triggered_at, now()),
                triggered_price = :triggered_price,
                attempts = attempts + 1
            WHERE id = :alert_id AND status = 'active'
            RETURNING id, user_id, symbol, direction, target_price, status, attempts,
                      created_at, triggered_at, triggered_price
            """
        )
        with self._engine.begin() as conn:
            row = conn.execute(
                stmt,
                {
                    "alert_id": int(alert_id),
                    "triggered_price": float(triggered_price),
                    "triggered_at": triggered_at,
                },
            ).mappings().first()
        return dict(row) if row is not None else None

    def requeue_alert(self, alert_id: int, *, max_attempts: int = 3) -> bool:
        """
        Reset a triggered alert back to ``'active'`` if ``attempts < max_attempts``.
        Returns True if the alert was re-queued for retry.
        """
        stmt = text(
            """
            UPDATE price_alerts
            SET status = 'active',
                triggered_at = NULL,
                triggered_price = NULL
            WHERE id = :alert_id AND status = 'triggered' AND attempts < :max_attempts
            """
        )
        with self._engine.begin() as conn:
            res = conn.execute(
                stmt,
                {"alert_id": int(alert_id), "max_attempts": int(max_attempts)},
            )
        return res.rowcount > 0

    def get_alert_by_id(self, user_id: int, alert_id: int) -> dict[str, Any] | None:
        """Fetch a single price alert owned by ``user_id``, or None."""
        stmt = text(
            """
            SELECT id, user_id, symbol, direction, target_price, status, attempts,
                   created_at, triggered_at, triggered_price
            FROM price_alerts
            WHERE id = :alert_id AND user_id = :user_id
            """
        )
        with self._engine.connect() as conn:
            row = conn.execute(
                stmt,
                {"alert_id": int(alert_id), "user_id": int(user_id)},
            ).mappings().first()
        return dict(row) if row is not None else None

    def count_active_alerts(self, user_id: int) -> int:
        """Count active price alerts owned by ``user_id``."""
        stmt = text(
            """
            SELECT COUNT(*)
            FROM price_alerts
            WHERE user_id = :user_id AND status = 'active'
            """
        )
        with self._engine.connect() as conn:
            return int(conn.execute(stmt, {"user_id": int(user_id)}).scalar_one())

    def create_alert(
        self,
        user_id: int,
        symbol: str,
        direction: str,
        target_price: float,
    ) -> dict[str, Any]:
        """Insert a new active price alert for ``user_id`` and return the created row."""
        clean_symbol = self._normalize_watchlist_symbol(symbol)
        clean_dir = str(direction).strip().lower()
        if clean_dir not in ("above", "below"):
            raise ValueError(f"Invalid direction {direction!r}; expected 'above' or 'below'")
        if not clean_symbol:
            raise ValueError("symbol must not be empty")
        if not math.isfinite(target_price) or target_price <= 0:
            raise ValueError("target_price must be a finite positive number")

        stmt = text(
            """
            INSERT INTO price_alerts (user_id, symbol, direction, target_price, status)
            VALUES (:user_id, :symbol, :direction, :target_price, 'active')
            RETURNING id, user_id, symbol, direction, target_price, status, attempts,
                      created_at, triggered_at, triggered_price
            """
        )
        with self._engine.begin() as conn:
            row = conn.execute(
                stmt,
                {
                    "user_id": int(user_id),
                    "symbol": clean_symbol,
                    "direction": clean_dir,
                    "target_price": float(target_price),
                },
            ).mappings().one()
        alert = dict(row)
        logger.info(
            "create_alert: id=%s user_id=%s symbol=%s direction=%s",
            alert["id"],
            user_id,
            clean_symbol,
            clean_dir,
        )
        return alert

    def update_alert_status(
        self,
        user_id: int,
        alert_id: int,
        status: str,
    ) -> dict[str, Any] | None:
        """
        Cancel or re-arm an alert owned by ``user_id``.
        Re-arming (``status='active'``) clears ``triggered_at`` and ``triggered_price``.
        Returns the updated row, or None if not found / not owned by ``user_id``.
        """
        clean_status = str(status).strip().lower()
        if clean_status not in ("active", "cancelled"):
            raise ValueError(f"Invalid alert status {status!r}; expected 'active' or 'cancelled'")

        if clean_status == "active":
            stmt = text(
                """
                UPDATE price_alerts
                SET status = 'active',
                    triggered_at = NULL,
                    triggered_price = NULL
                WHERE id = :alert_id AND user_id = :user_id
                RETURNING id, user_id, symbol, direction, target_price, status, attempts,
                          created_at, triggered_at, triggered_price
                """
            )
        else:
            stmt = text(
                """
                UPDATE price_alerts
                SET status = 'cancelled'
                WHERE id = :alert_id AND user_id = :user_id
                RETURNING id, user_id, symbol, direction, target_price, status, attempts,
                          created_at, triggered_at, triggered_price
                """
            )
        with self._engine.begin() as conn:
            row = conn.execute(
                stmt,
                {"alert_id": int(alert_id), "user_id": int(user_id)},
            ).mappings().first()
        return dict(row) if row is not None else None

    def delete_alert(self, user_id: int, alert_id: int) -> bool:
        """Delete a price alert owned by ``user_id``. Returns True if deleted."""
        stmt = text(
            """
            DELETE FROM price_alerts
            WHERE id = :alert_id AND user_id = :user_id
            """
        )
        with self._engine.begin() as conn:
            res = conn.execute(
                stmt,
                {"alert_id": int(alert_id), "user_id": int(user_id)},
            )
        return res.rowcount > 0

    # -------------------------------------------------------------------------
    # Web Push Subscription Methods
    # -------------------------------------------------------------------------

    def list_push_subscriptions(self, user_id: int) -> list[dict[str, Any]]:
        """List all push subscriptions owned by ``user_id``."""
        stmt = text(
            """
            SELECT id, user_id, endpoint, p256dh, auth, user_agent,
                   created_at, last_success_at
            FROM push_subscriptions
            WHERE user_id = :user_id
            ORDER BY created_at ASC, id ASC
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(stmt, {"user_id": int(user_id)}).mappings().all()
        return [dict(row) for row in rows]

    def upsert_push_subscription(
        self,
        user_id: int,
        endpoint: str,
        p256dh: str,
        auth: str,
        user_agent: str | None = None,
    ) -> dict[str, Any]:
        """
        Upsert a push subscription keyed by ``endpoint``.
        On conflict, transfers ownership to the new ``user_id`` (an endpoint
        identifies one browser profile) and refreshes keys/user_agent/last_success_at.
        """
        stmt = text(
            """
            INSERT INTO push_subscriptions
                (user_id, endpoint, p256dh, auth, user_agent, last_success_at)
            VALUES
                (:user_id, :endpoint, :p256dh, :auth, :user_agent, NULL)
            ON CONFLICT (endpoint) DO UPDATE SET
                user_id = EXCLUDED.user_id,
                p256dh = EXCLUDED.p256dh,
                auth = EXCLUDED.auth,
                user_agent = EXCLUDED.user_agent,
                last_success_at = EXCLUDED.last_success_at
            RETURNING id, user_id, endpoint, p256dh, auth, user_agent,
                      created_at, last_success_at
            """
        )
        with self._engine.begin() as conn:
            row = conn.execute(
                stmt,
                {
                    "user_id": int(user_id),
                    "endpoint": endpoint,
                    "p256dh": p256dh,
                    "auth": auth,
                    "user_agent": user_agent,
                },
            ).mappings().one()
        return dict(row)

    def delete_push_subscription(self, user_id: int, endpoint: str) -> bool:
        """Delete a push subscription matching both ``endpoint`` AND ``user_id``."""
        stmt = text(
            """
            DELETE FROM push_subscriptions
            WHERE endpoint = :endpoint AND user_id = :user_id
            """
        )
        with self._engine.begin() as conn:
            res = conn.execute(
                stmt,
                {"endpoint": endpoint, "user_id": int(user_id)},
            )
        return res.rowcount > 0

    def mark_push_subscription_success(self, subscription_id: int) -> None:
        """Record the timestamp of the latest successful push delivery."""
        stmt = text(
            """
            UPDATE push_subscriptions
            SET last_success_at = now()
            WHERE id = :subscription_id
            """
        )
        with self._engine.begin() as conn:
            conn.execute(stmt, {"subscription_id": int(subscription_id)})

    def check_connection(self) -> dict[str, Any]:
        """
        Verify connectivity status across all three backing stores.
        Never raises; individual store failures return ``{"status": "down", "error": ...}``.
        """
        checks: dict[str, Callable[[], dict[str, Any]]] = {
            "postgres": postgres.check_connection,
            "mongodb": mongo_store.check_connection,
            "redis": redis_cache.check_connection,
        }
        results: dict[str, Any] = {}
        for name, probe in checks.items():
            try:
                results[name] = probe()
            except Exception as exc:
                logger.warning("Health check failed for %s: %s", name, exc)
                results[name] = {"status": "down", "error": str(exc)[:200]}
        return results
