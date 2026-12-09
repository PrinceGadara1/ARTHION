"""
src/signals/features_signal.py

Step 2.3-S2: Strictly causal 30-feature vector for the 5-day signal classifier.
Reuses panel normalization, technical/market helpers from src/forecasting/features.py,
SMA from src/analytics/indicators.py, and sentiment alignment from
src/forecasting/sentiment_features.py.

No shift(-h) or target columns ever live here. Missing flows/sentiment stay NaN.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from config import settings
from src.analytics.indicators import sma
from src.forecasting.features import (
    _compute_nifty_return,
    _compute_symbol_features,
    _ensure_panel_columns,
)
from src.forecasting.sentiment_features import build_sentiment_features
from src.utils.logger import get_logger

logger = get_logger(__name__)

TREND_FEATURE_COLUMNS = [
    "ma5",
    "ma20",
    "ma50",
    "ma200",
    "ma20_vs_ma50",
    "ma50_vs_ma200",
    "dist_52w_high",
    "ret_5d",
    "ret_20d",
]

OSCILLATOR_FEATURE_COLUMNS = [
    "rsi_14",
    "macd",
    "macd_hist",
    "bb_position",
]

VOL_VOLUME_FEATURE_COLUMNS = [
    "vol_20d",
    "vol_60d",
    "vol_change_20d",
    "mdd_60d",
]

MARKET_SECTOR_FEATURE_COLUMNS = [
    "nifty_ret_5d",
    "nifty_ret_20d",
    "sector_ret_5d",
    "sector_ret_20d",
    "rel_nifty_20d",
    "rel_sector_20d",
    "beta_60d",
]

CALENDAR_FEATURE_COLUMNS = [
    "day_of_week",
    "month",
]

FLOW_FEATURE_COLUMNS = [
    "fii_net_5d",
    "dii_net_5d",
]

SENTIMENT_FEATURE_COLUMNS = [
    "sent_3d_mean",
    "n_articles_3d",
]

TECHNICAL_MARKET_COLUMNS = (
    TREND_FEATURE_COLUMNS
    + OSCILLATOR_FEATURE_COLUMNS
    + VOL_VOLUME_FEATURE_COLUMNS
    + MARKET_SECTOR_FEATURE_COLUMNS
)

SIGNAL_FEATURE_COLUMNS = (
    TECHNICAL_MARKET_COLUMNS
    + CALENDAR_FEATURE_COLUMNS
    + FLOW_FEATURE_COLUMNS
    + SENTIMENT_FEATURE_COLUMNS
)


def _rolling_mdd(window_vals: np.ndarray) -> float:
    """Trailing peak-to-trough maximum drawdown (<= 0.0) inside a rolling window."""
    if np.isnan(window_vals).any() or np.any(window_vals <= 0.0):
        return float("nan")
    peaks = np.maximum.accumulate(window_vals)
    drawdowns = window_vals / peaks - 1.0
    return float(np.min(drawdowns))


def _compute_extended_symbol_features(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute per-symbol base technicals (via Step 2.2 helper) plus Step 2.3 extensions."""
    grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    base = _compute_symbol_features(grp)

    close = grp["close"]
    sma20 = sma(close, 20)
    sma50 = sma(close, 50).replace(0.0, np.nan)
    sma200 = sma(close, 200).replace(0.0, np.nan)

    prev_20 = close.shift(20).replace(0.0, np.nan)
    high_252 = close.rolling(window=252, min_periods=252).max().replace(0.0, np.nan)

    base["ma200"] = close / sma200 - 1.0
    base["ma20_vs_ma50"] = sma20 / sma50 - 1.0
    base["ma50_vs_ma200"] = sma50 / sma200 - 1.0
    base["dist_52w_high"] = close / high_252 - 1.0
    base["ret_20d"] = close / prev_20 - 1.0
    base["vol_60d"] = base["ret_1d"].rolling(window=60, min_periods=60).std(ddof=1)
    base["mdd_60d"] = close.rolling(window=60, min_periods=60).apply(_rolling_mdd, raw=True)
    return base


def _compute_peer_mean(
    frame: pd.DataFrame,
    value_col: str,
    sector_map: dict[str, str],
) -> pd.Series:
    """Same-day mean of `value_col` across sector peers EXCLUDING self (0.0 if no peers)."""
    sector_col = frame["symbol"].map(sector_map)
    valid_val = frame[value_col].where(sector_col.notna() & frame[value_col].notna())

    tmp = pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "sector": sector_col,
            "val": valid_val,
        },
        index=frame.index,
    )
    grp = tmp.groupby(["trade_date", "sector"], dropna=True)["val"]
    sec_sum = grp.transform("sum")
    sec_cnt = grp.transform("count")

    has_self = tmp["val"].notna()
    peer_cnt = np.where(has_self, sec_cnt - 1, sec_cnt)
    peer_sum = np.where(has_self, sec_sum - tmp["val"], sec_sum)

    peer_mean = np.where(peer_cnt > 0, peer_sum / np.where(peer_cnt > 0, peer_cnt, 1), 0.0)
    return pd.Series(peer_mean, index=frame.index, dtype=float)


def _compute_nifty_horizon_returns(
    trade_dates: pd.Series,
    index_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Align 1-day, 5-day, and 20-day NIFTY index returns to panel trade_dates."""
    if index_df is None or index_df.empty:
        return pd.DataFrame(
            {
                "nifty_ret_1d": np.zeros(len(trade_dates), dtype=float),
                "nifty_ret_5d": np.zeros(len(trade_dates), dtype=float),
                "nifty_ret_20d": np.zeros(len(trade_dates), dtype=float),
            },
            index=trade_dates.index,
        )

    idx_work = index_df.copy()
    if "trade_date" not in idx_work.columns and idx_work.index.name == "trade_date":
        idx_work = idx_work.reset_index()

    idx_work["trade_date"] = pd.to_datetime(idx_work["trade_date"]).dt.date
    idx_work["close"] = pd.to_numeric(idx_work["close"], errors="coerce").astype(float)
    idx_work = idx_work.dropna(subset=["trade_date", "close"])
    idx_work = idx_work.sort_values("trade_date", kind="mergesort").drop_duplicates("trade_date", keep="last")

    idx_work["nifty_ret_5d"] = idx_work["close"] / idx_work["close"].shift(5).replace(0.0, np.nan) - 1.0
    idx_work["nifty_ret_20d"] = idx_work["close"] / idx_work["close"].shift(20).replace(0.0, np.nan) - 1.0

    ret1 = _compute_nifty_return(trade_dates, idx_work)
    ret5_map = idx_work.set_index("trade_date")["nifty_ret_5d"]
    ret20_map = idx_work.set_index("trade_date")["nifty_ret_20d"]

    return pd.DataFrame(
        {
            "nifty_ret_1d": ret1,
            "nifty_ret_5d": trade_dates.map(ret5_map).astype(float),
            "nifty_ret_20d": trade_dates.map(ret20_map).astype(float),
        },
        index=trade_dates.index,
    )


def _compute_rolling_beta(
    feat_df: pd.DataFrame,
    has_index: bool,
) -> pd.Series:
    """Compute causal trailing 60-day cov(stock_ret, nifty_ret) / var(nifty_ret) per symbol."""
    if not has_index:
        return pd.Series(0.0, index=feat_df.index, dtype=float)

    def _sym_beta(grp: pd.DataFrame) -> pd.Series:
        # Allow minor index/stock calendar mismatches (e.g. Muhurat session) without
        # dropping 60 subsequent days; warm-up is still gated by vol_60d/ma200/dist_52w_high.
        cov60 = grp["ret_1d"].rolling(window=60, min_periods=45).cov(grp["nifty_ret_1d"])
        var60 = grp["nifty_ret_1d"].rolling(window=60, min_periods=45).var(ddof=1).replace(0.0, np.nan)
        return cov60 / var60

    parts = [_sym_beta(grp) for _, grp in feat_df.groupby("symbol", sort=False)]
    return pd.concat(parts).sort_index()


def _compute_flow_features(
    trade_dates: pd.Series,
    flows_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Compute causal, 1-trading-day lagged FII/DII flow z-scores:
      5-day sum of net flow / trailing 250-day std of that 5-day sum, shifted by 1 day.
    Missing flow history remains NaN (never 0).
    """
    if flows_df is None or flows_df.empty:
        return pd.DataFrame(
            {
                "fii_net_5d": np.full(len(trade_dates), np.nan, dtype=float),
                "dii_net_5d": np.full(len(trade_dates), np.nan, dtype=float),
            },
            index=trade_dates.index,
        )

    fl = flows_df.copy()
    if "trade_date" not in fl.columns and fl.index.name == "trade_date":
        fl = fl.reset_index()

    fl["trade_date"] = pd.to_datetime(fl["trade_date"]).dt.date
    for col in ("fii_net", "dii_net"):
        fl[col] = pd.to_numeric(fl[col], errors="coerce").astype(float) if col in fl.columns else np.nan

    fl = fl.sort_values("trade_date", kind="mergesort").drop_duplicates("trade_date", keep="last")

    # Build a sorted calendar across flow dates and panel dates so shift(1) lags
    # strictly by one trading day without bridging multi-year gaps in sum_5d.
    calendar_dates = pd.Index(
        sorted(set(fl["trade_date"].dropna()).union(set(trade_dates.dropna()))),
        name="trade_date",
    )
    cal_df = pd.DataFrame(index=calendar_dates).join(fl.set_index("trade_date")[["fii_net", "dii_net"]], how="left")

    out_cal = pd.DataFrame(index=calendar_dates)
    for src_col, dst_col in (("fii_net", "fii_net_5d"), ("dii_net", "dii_net_5d")):
        sum_5d = cal_df[src_col].rolling(window=5, min_periods=5).sum()
        std_250 = sum_5d.rolling(window=250, min_periods=20).std(ddof=1).replace(0.0, np.nan)
        z_5d = sum_5d / std_250
        # Flows for day d are published after close, so usable only from day d+1.
        out_cal[dst_col] = z_5d.shift(1)

    return pd.DataFrame(
        {
            "fii_net_5d": trade_dates.map(out_cal["fii_net_5d"]).astype(float),
            "dii_net_5d": trade_dates.map(out_cal["dii_net_5d"]).astype(float),
        },
        index=trade_dates.index,
    )


def _compute_signal_sentiment_features(
    panel_keys: pd.DataFrame,
    sentiment_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Reuse Step 2.2 sentiment builder for sent_3d_mean and compute causal 3-day
    trailing n_articles_3d (t-3..t-1), keeping NaN when no news exists.
    """
    sent_base = build_sentiment_features(panel_keys, sentiment_df)
    n_articles_3d = sent_base.groupby(level="symbol", sort=False)["n_articles"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).sum()
    )
    return pd.DataFrame(
        {
            "sent_3d_mean": sent_base["sent_3d_mean"].astype(float),
            "n_articles_3d": n_articles_3d.astype(float),
        },
        index=sent_base.index,
    )


def build_signal_features(
    panel: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
    flows_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build the strictly causal 30-feature matrix indexed by (symbol, trade_date).
    Warm-up NaN rows are dropped on the 24 technical/market columns only;
    calendar, flows, and sentiment columns keep their values (NaN allowed in flows/sentiment).
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    df = _ensure_panel_columns(panel)
    if df.empty:
        return pd.DataFrame(columns=SIGNAL_FEATURE_COLUMNS, index=empty_idx)

    sector_lookup = sector_map if sector_map is not None else settings.NIFTY_50_SECTORS

    per_symbol_parts = [_compute_extended_symbol_features(grp) for _, grp in df.groupby("symbol", sort=False)]
    feat_df = pd.concat(per_symbol_parts, ignore_index=True)

    has_index = index_df is not None and not index_df.empty
    nifty_df = _compute_nifty_horizon_returns(feat_df["trade_date"], index_df)
    feat_df["nifty_ret_1d"] = nifty_df["nifty_ret_1d"]
    feat_df["nifty_ret_5d"] = nifty_df["nifty_ret_5d"]
    feat_df["nifty_ret_20d"] = nifty_df["nifty_ret_20d"]

    feat_df["sector_ret_5d"] = _compute_peer_mean(feat_df, "ret_5d", sector_lookup)
    feat_df["sector_ret_20d"] = _compute_peer_mean(feat_df, "ret_20d", sector_lookup)
    feat_df["rel_nifty_20d"] = feat_df["ret_20d"] - feat_df["nifty_ret_20d"]
    feat_df["rel_sector_20d"] = feat_df["ret_20d"] - feat_df["sector_ret_20d"]
    feat_df["beta_60d"] = _compute_rolling_beta(feat_df, has_index=has_index)

    flow_feats = _compute_flow_features(feat_df["trade_date"], flows_df)
    feat_df["fii_net_5d"] = flow_feats["fii_net_5d"]
    feat_df["dii_net_5d"] = flow_feats["dii_net_5d"]

    sent_feats = _compute_signal_sentiment_features(feat_df[["symbol", "trade_date"]], sentiment_df)
    feat_df = feat_df.set_index(["symbol", "trade_date"])
    feat_df["sent_3d_mean"] = sent_feats["sent_3d_mean"]
    feat_df["n_articles_3d"] = sent_feats["n_articles_3d"]

    feat_df[SIGNAL_FEATURE_COLUMNS] = feat_df[SIGNAL_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    total_rows = len(feat_df)
    warmup_nan_mask = feat_df[TECHNICAL_MARKET_COLUMNS].isna().any(axis=1)
    n_dropped = int(warmup_nan_mask.sum())
    feat_df = feat_df.loc[~warmup_nan_mask, SIGNAL_FEATURE_COLUMNS].sort_index()

    logger.info(
        "build_signal_features: input=%d | dropped_tech_warmup=%d | remaining=%d",
        total_rows,
        n_dropped,
        len(feat_df),
    )
    return feat_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.signals.features_signal",
        description="Build and inspect the 30-feature Step 2.3 signal matrix.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["RELIANCE", "TCS"],
        help="Bare NSE symbols to inspect (default: RELIANCE TCS).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.database.data_store import DataStore
    from src.forecasting.dataset import load_index, load_panel
    from src.forecasting.sentiment_features import load_daily_sentiment

    args = _build_parser().parse_args(argv)
    with DataStore() as store:
        panel = load_panel(symbols=args.symbols, store=store)
        flows_df = store.get_fii_dii()
    index_df = load_index()
    sentiment_df = load_daily_sentiment()

    features = build_signal_features(
        panel=panel,
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sentiment_df,
    )
    print(f"Shape: {features.shape} ({len(SIGNAL_FEATURE_COLUMNS)} columns)")
    print("\nTail (last 5 rows):")
    print(features.tail(5).to_string())
    print("\nNaN share per column:")
    nan_share = (features.isna().mean() * 100.0).round(2).astype(str) + "%"
    print(nan_share.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
