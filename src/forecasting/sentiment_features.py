"""
src/forecasting/sentiment_features.py

Step 2.2-S8: Load daily_sentiment from TimescaleDB, join strictly on
(symbol, trade_date) without forward-filling or fabricating zeros, compute
backward-looking 3-trading-day mean sentiment, and write coverage report.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text

from config import settings
from src.database.postgres import connection_scope
from src.utils.logger import get_logger

logger = get_logger(__name__)

SENTIMENT_RAW_COLUMNS = [
    "symbol",
    "trade_date",
    "finbert_score",
    "vader_score",
    "n_articles",
]

SENTIMENT_FEATURE_COLUMNS = [
    "finbert_score",
    "n_articles",
    "has_news",
    "sent_3d_mean",
]

DEFAULT_COVERAGE_REPORT = settings.PROJECT_ROOT / "reports" / "forecasting" / "sentiment_coverage.md"
MIN_ERA_TRADING_DAYS = 60


def load_daily_sentiment(
    start_date: str | date | None = None,
    end_date: str | date | None = None,
) -> pd.DataFrame:
    """
    Load daily_sentiment rows from TimescaleDB via connection_scope().
    The 15:30 IST as-of cutoff is already enforced by Step 2.1-S5 aggregation.
    """
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if start_date is not None:
        clauses.append("trade_date >= :start_date")
        params["start_date"] = pd.Timestamp(start_date).date()
    if end_date is not None:
        clauses.append("trade_date <= :end_date")
        params["end_date"] = pd.Timestamp(end_date).date()

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = text(
        f"""
        SELECT symbol, trade_date, finbert_score, vader_score, n_articles
        FROM daily_sentiment
        {where_sql}
        ORDER BY symbol, trade_date
        """
    )

    with connection_scope() as conn:
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        logger.warning("load_daily_sentiment: 0 rows returned from daily_sentiment")
        return pd.DataFrame(columns=SENTIMENT_RAW_COLUMNS)

    df = pd.DataFrame(rows, columns=SENTIMENT_RAW_COLUMNS)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["finbert_score"] = pd.to_numeric(df["finbert_score"], errors="coerce").astype(float)
    df["vader_score"] = pd.to_numeric(df["vader_score"], errors="coerce").astype(float)
    df["n_articles"] = pd.to_numeric(df["n_articles"], errors="coerce").astype(float)
    df = df.sort_values(["symbol", "trade_date"], kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last").reset_index(drop=True)

    logger.info(
        "load_daily_sentiment: loaded %d rows across %d symbols (%s..%s)",
        len(df),
        df["symbol"].nunique(),
        df["trade_date"].min(),
        df["trade_date"].max(),
    )
    return df


def _to_panel_keys(panel_or_index: pd.DataFrame | pd.MultiIndex) -> pd.DataFrame:
    """Extract normalized (symbol, trade_date) key frame preserving row order."""
    if isinstance(panel_or_index, pd.MultiIndex):
        if list(panel_or_index.names) != ["symbol", "trade_date"]:
            if "symbol" not in panel_or_index.names or "trade_date" not in panel_or_index.names:
                raise ValueError("MultiIndex must contain 'symbol' and 'trade_date'")
        keys = pd.DataFrame(
            {
                "symbol": panel_or_index.get_level_values("symbol"),
                "trade_date": panel_or_index.get_level_values("trade_date"),
            }
        )
    elif isinstance(panel_or_index, pd.DataFrame):
        if isinstance(panel_or_index.index, pd.MultiIndex) and {
            "symbol",
            "trade_date",
        }.issubset(set(panel_or_index.index.names)):
            keys = pd.DataFrame(
                {
                    "symbol": panel_or_index.index.get_level_values("symbol"),
                    "trade_date": panel_or_index.index.get_level_values("trade_date"),
                }
            )
        elif {"symbol", "trade_date"}.issubset(set(panel_or_index.columns)):
            keys = panel_or_index[["symbol", "trade_date"]].copy()
        else:
            raise ValueError("DataFrame must have ('symbol', 'trade_date') in index or columns")
    else:
        raise TypeError(f"Expected DataFrame or MultiIndex, got {type(panel_or_index).__name__}")

    keys["symbol"] = keys["symbol"].astype(str).str.strip().str.upper()
    keys["trade_date"] = pd.to_datetime(keys["trade_date"]).dt.date
    return keys


def build_sentiment_features(
    panel_or_index: pd.DataFrame | pd.MultiIndex,
    sentiment_df: pd.DataFrame | None,
    *,
    leak_shift_days: int = 0,
) -> pd.DataFrame:
    """
    Join daily_sentiment onto (symbol, trade_date) and compute:
      - finbert_score (NaN when no row on that date; never 0, never forward-filled)
      - n_articles (NaN when no row on that date; never 0)
      - has_news (1 when a daily_sentiment row exists for (symbol, trade_date), else 0)
      - sent_3d_mean (mean of finbert_score over present rows in the previous 3 trading days, NaN if none)

    Set leak_shift_days=-1 ONLY for Break 1 leakage demonstration.
    """
    keys = _to_panel_keys(panel_or_index)
    if keys.empty:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
        return pd.DataFrame(columns=SENTIMENT_FEATURE_COLUMNS, index=empty_idx)

    if sentiment_df is None or sentiment_df.empty:
        sent_clean = pd.DataFrame(columns=["symbol", "trade_date", "finbert_score", "n_articles"])
    else:
        sent_clean = sentiment_df.copy()
        sent_clean["symbol"] = sent_clean["symbol"].astype(str).str.strip().str.upper()
        sent_clean["trade_date"] = pd.to_datetime(sent_clean["trade_date"]).dt.date
        sent_clean["finbert_score"] = pd.to_numeric(sent_clean["finbert_score"], errors="coerce").astype(float)
        sent_clean["n_articles"] = pd.to_numeric(sent_clean["n_articles"], errors="coerce").astype(float)
        sent_clean = sent_clean.sort_values(["symbol", "trade_date"], kind="mergesort")
        sent_clean = sent_clean.drop_duplicates(subset=["symbol", "trade_date"], keep="last")
        sent_clean = sent_clean[["symbol", "trade_date", "finbert_score", "n_articles"]]

    merged = keys.merge(sent_clean, on=["symbol", "trade_date"], how="left", sort=False)
    merged = merged.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)

    if leak_shift_days != 0:
        logger.warning(
            "build_sentiment_features: leak_shift_days=%d applied (LOOK-AHEAD LEAKAGE MODE)",
            leak_shift_days,
        )
        merged["finbert_score"] = merged.groupby("symbol", sort=False)["finbert_score"].shift(
            leak_shift_days
        )
        merged["n_articles"] = merged.groupby("symbol", sort=False)["n_articles"].shift(
            leak_shift_days
        )

    merged["has_news"] = (
        merged["finbert_score"].notna() | merged["n_articles"].notna()
    ).astype(int)

    # Strictly backward-looking over the previous 3 trading days (t-3, t-2, t-1).
    merged["sent_3d_mean"] = merged.groupby("symbol", sort=False)["finbert_score"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )

    out = merged.set_index(["symbol", "trade_date"])[SENTIMENT_FEATURE_COLUMNS].sort_index()
    return out


def summarize_sentiment_coverage(
    panel_or_index: pd.DataFrame | pd.MultiIndex,
    sentiment_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Compute era bounds, row counts, and monthly % of symbol-days with news."""
    keys = _to_panel_keys(panel_or_index)
    if sentiment_df is None or sentiment_df.empty:
        return {
            "first_date": None,
            "last_date": None,
            "sentiment_rows": 0,
            "era_trading_days": 0,
            "era_symbol_days": 0,
            "matched_news_rows": 0,
            "under_60_days": True,
            "monthly": pd.DataFrame(columns=["month", "symbol_days", "news_rows", "pct_with_news"]),
        }

    sent = sentiment_df.copy()
    sent["symbol"] = sent["symbol"].astype(str).str.strip().str.upper()
    sent["trade_date"] = pd.to_datetime(sent["trade_date"]).dt.date
    sent = sent.drop_duplicates(subset=["symbol", "trade_date"], keep="last")

    first_date: date = sent["trade_date"].min()
    last_date: date = sent["trade_date"].max()

    era_keys = keys.loc[keys["trade_date"] >= first_date].copy()
    era_trading_days = int(era_keys["trade_date"].nunique())

    joined = era_keys.merge(
        sent[["symbol", "trade_date", "n_articles"]].assign(has_news=1),
        on=["symbol", "trade_date"],
        how="left",
    )
    joined["has_news"] = joined["has_news"].fillna(0).astype(int)
    joined["month"] = pd.to_datetime(joined["trade_date"]).dt.strftime("%Y-%m")

    monthly = (
        joined.groupby("month", sort=True)
        .agg(
            symbol_days=("has_news", "count"),
            news_rows=("has_news", "sum"),
        )
        .reset_index()
    )
    monthly["pct_with_news"] = np.where(
        monthly["symbol_days"] > 0,
        100.0 * monthly["news_rows"] / monthly["symbol_days"],
        0.0,
    )

    return {
        "first_date": first_date,
        "last_date": last_date,
        "sentiment_rows": int(len(sent)),
        "era_trading_days": era_trading_days,
        "era_symbol_days": int(len(era_keys)),
        "matched_news_rows": int(joined["has_news"].sum()),
        "under_60_days": era_trading_days < MIN_ERA_TRADING_DAYS,
        "monthly": monthly,
    }


def write_sentiment_coverage_report(
    panel_or_index: pd.DataFrame | pd.MultiIndex,
    sentiment_df: pd.DataFrame | None,
    output_path: Path = DEFAULT_COVERAGE_REPORT,
) -> tuple[Path, dict[str, Any]]:
    """Write reports/forecasting/sentiment_coverage.md and return (path, summary)."""
    summary = summarize_sentiment_coverage(panel_or_index, sentiment_df)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Step 2.2-S8: Daily Sentiment Coverage Report",
        "",
    ]

    if summary["under_60_days"]:
        warn_msg = (
            f"Sentiment era has only {summary['era_trading_days']} trading days "
            f"(under {MIN_ERA_TRADING_DAYS} trading days); statistical power is limited "
            "and A-vs-B confidence intervals will be wide."
        )
        logger.warning("SENTIMENT COVERAGE WARNING: %s", warn_msg)
        lines.extend([f"> **WARNING**: {warn_msg}", ""])

    overall_pct = (
        100.0 * summary["matched_news_rows"] / summary["era_symbol_days"]
        if summary["era_symbol_days"] > 0
        else 0.0
    )
    lines.extend(
        [
            f"- **First `daily_sentiment` date**: `{summary['first_date']}`",
            f"- **Latest `daily_sentiment` date**: `{summary['last_date']}`",
            f"- **`daily_sentiment` rows loaded**: {summary['sentiment_rows']}",
            f"- **Era trading days (in price panel)**: {summary['era_trading_days']}",
            f"- **Era symbol-days**: {summary['era_symbol_days']}",
            f"- **Matched symbol-days with news**: {summary['matched_news_rows']} ({overall_pct:.2f}%)",
            "",
            "## Monthly News Coverage (% of Symbol-Days with News)",
            "| Month | Symbol-Days | News Rows | % With News |",
            "|---|---:|---:|---:|",
        ]
    )

    monthly: pd.DataFrame = summary["monthly"]
    if monthly.empty:
        lines.append("| (none) | 0 | 0 | 0.00% |")
    else:
        for _, row in monthly.iterrows():
            lines.append(
                f"| `{row['month']}` | {int(row['symbol_days'])} | "
                f"{int(row['news_rows'])} | {float(row['pct_with_news']):.2f}% |"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote sentiment coverage report to %s", output_path)
    return output_path, summary
