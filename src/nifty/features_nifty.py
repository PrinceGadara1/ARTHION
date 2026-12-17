"""
src/nifty/features_nifty.py

Step 2.4-S8: Strictly point-in-time feature builder and target for next-day
NIFTY 50 direction forecasting (prediction for trading day T made at 08:30 IST).

Timing contract:
  - Indian series (NIFTY index, constituent panel, FII/DII flows, INDIAVIX)
    use data <= T-1 (previous Indian trading day).
  - US / FX / commodity series (SPX, USDINR, BRENT) use the latest session
    with calendar date < T (max 4-calendar-day staleness; never forward-filled
    over multi-day outages).
  - shift(-1) is permitted ONLY inside make_nifty_target().
"""

from __future__ import annotations

import argparse
from datetime import date
import sys

import numpy as np
import pandas as pd

from src.analytics.indicators import rsi, sma
from src.database.data_store import DataStore
from src.forecasting.dataset import load_index, load_panel
from src.utils.logger import get_logger

logger = get_logger(__name__)

NIFTY_FEATURE_COLUMNS: list[str] = [
    "nifty_ret_1d",
    "nifty_ret_5d",
    "nifty_ret_20d",
    "nifty_rsi_14",
    "nifty_vol_20d",
    "nifty_dist_ma50",
    "const_vw_ret_1d",
    "breadth_1d",
    "breadth_5d",
    "fii_z_5d",
    "dii_z_5d",
    "indiavix_level",
    "indiavix_chg_1d",
    "usdinr_ret_1d",
    "brent_ret_1d",
    "spx_ret_1d",
    "day_of_week",
]

_MACRO_MAX_STALE_DAYS = 4


def _normalize_index_df(index_df: pd.DataFrame) -> pd.DataFrame:
    if index_df is None or index_df.empty:
        return pd.DataFrame(columns=["trade_date", "close"])

    work = index_df.copy()
    if "trade_date" not in work.columns and work.index.name == "trade_date":
        work = work.reset_index()

    missing = {"trade_date", "close"} - set(work.columns)
    if missing:
        raise ValueError(f"index_df missing required columns: {sorted(missing)}")

    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["close"] = pd.to_numeric(work["close"], errors="coerce").astype(float)
    work = work.dropna(subset=["trade_date"])
    work = work.sort_values("trade_date", kind="mergesort")
    work = work.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
    return work[["trade_date", "close"]]


def _normalize_panel(panel: pd.DataFrame | None) -> pd.DataFrame:
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["symbol", "trade_date", "close", "volume"])

    if isinstance(panel.index, pd.MultiIndex) or panel.index.name in {"symbol", "trade_date"}:
        df = panel.reset_index()
    else:
        df = panel.copy()

    missing = {"symbol", "trade_date", "close", "volume"} - set(df.columns)
    if missing:
        raise ValueError(f"panel missing required columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce").astype(float)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype(float)
    df = df.dropna(subset=["symbol", "trade_date"])
    df = df.sort_values(["symbol", "trade_date"], kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last").reset_index(drop=True)
    return df[["symbol", "trade_date", "close", "volume"]]


def _compute_constituent_features(panel: pd.DataFrame | None) -> pd.DataFrame:
    """
    Compute per-trading-day traded-value-weighted 1d return and 1d/5d breadth.
    Weights = 20-day average (close * volume) lagged 1 day.
    """
    cols = ["const_vw_ret_1d", "breadth_1d", "breadth_5d"]
    df = _normalize_panel(panel)
    if df.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="trade_date"))

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        close = grp["close"]
        prev_1 = close.shift(1).where(close.shift(1) > 0.0)
        prev_5 = close.shift(5).where(close.shift(5) > 0.0)
        ret_1d = close / prev_1 - 1.0
        ret_5d = close / prev_5 - 1.0

        traded_val = close * grp["volume"]
        # Lagged 1 day so day d's return is weighted only by prior 20-day liquidity.
        weight = traded_val.rolling(window=20, min_periods=20).mean().shift(1)

        parts.append(
            pd.DataFrame(
                {
                    "trade_date": grp["trade_date"],
                    "ret_1d": ret_1d,
                    "ret_5d": ret_5d,
                    "weight": weight,
                }
            )
        )

    all_rows = pd.concat(parts, ignore_index=True)

    valid_w = (
        all_rows["ret_1d"].notna()
        & all_rows["weight"].notna()
        & np.isfinite(all_rows["weight"])
        & (all_rows["weight"] > 0.0)
    )
    all_rows["w_used"] = np.where(valid_w, all_rows["weight"], np.nan)
    all_rows["w_ret"] = np.where(valid_w, all_rows["weight"] * all_rows["ret_1d"], np.nan)
    all_rows["up_1d"] = np.where(all_rows["ret_1d"].notna(), (all_rows["ret_1d"] > 0.0).astype(float), np.nan)
    all_rows["up_5d"] = np.where(all_rows["ret_5d"].notna(), (all_rows["ret_5d"] > 0.0).astype(float), np.nan)

    grouped = all_rows.groupby("trade_date", sort=True)
    sum_w = grouped["w_used"].sum(min_count=1)
    sum_w_ret = grouped["w_ret"].sum(min_count=1)
    vw_ret = np.where(sum_w > 0.0, sum_w_ret / sum_w, np.nan)

    out = pd.DataFrame(
        {
            "const_vw_ret_1d": vw_ret,
            "breadth_1d": grouped["up_1d"].mean().values,
            "breadth_5d": grouped["up_5d"].mean().values,
        },
        index=sum_w.index,
    )
    out.index.name = "trade_date"
    return out


def _compute_flow_zscores(flows_df: pd.DataFrame | None) -> pd.DataFrame:
    """Compute 5-day rolling z-scores for fii_net and dii_net (NaN preserved, never 0)."""
    cols = ["fii_z_5d", "dii_z_5d"]
    if flows_df is None or flows_df.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="trade_date"))

    work = flows_df.copy()
    if "trade_date" not in work.columns and work.index.name == "trade_date":
        work = work.reset_index()
    if not {"trade_date", "fii_net", "dii_net"}.issubset(work.columns):
        return pd.DataFrame(columns=cols, index=pd.Index([], name="trade_date"))

    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["fii_net"] = pd.to_numeric(work["fii_net"], errors="coerce").astype(float)
    work["dii_net"] = pd.to_numeric(work["dii_net"], errors="coerce").astype(float)
    work = work.dropna(subset=["trade_date"])
    work = work.sort_values("trade_date", kind="mergesort")
    work = work.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    out = pd.DataFrame(index=pd.Index(work["trade_date"], name="trade_date"))
    for src_col, dst_col in (("fii_net", "fii_z_5d"), ("dii_net", "dii_z_5d")):
        s = work[src_col]
        mean5 = s.rolling(window=5, min_periods=5).mean()
        std5 = s.rolling(window=5, min_periods=5).std(ddof=1)
        z = np.where(std5 > 0.0, (s - mean5) / std5, np.nan)
        out[dst_col] = z
    return out


def _normalize_macro_df(macro_df: pd.DataFrame | None) -> pd.DataFrame:
    if macro_df is None or macro_df.empty:
        return pd.DataFrame(columns=["series", "trade_date", "close"])

    work = macro_df.copy()
    missing = {"series", "trade_date", "close"} - set(work.columns)
    if missing:
        raise ValueError(f"macro_df missing required columns: {sorted(missing)}")

    work["series"] = work["series"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["close"] = pd.to_numeric(work["close"], errors="coerce").astype(float)
    work = work.dropna(subset=["series", "trade_date"])
    work = work.sort_values(["series", "trade_date"], kind="mergesort")
    work = work.drop_duplicates(subset=["series", "trade_date"], keep="last").reset_index(drop=True)
    return work[["series", "trade_date", "close"]]


def _compute_strictly_prior_macro_return(
    target_dates: pd.Series,
    macro_norm: pd.DataFrame,
    series_name: str,
    *,
    max_stale_days: int = _MACRO_MAX_STALE_DAYS,
) -> pd.Series:
    """
    For each Indian trading day T, look up the 1-day return of `series_name`
    from the latest session with calendar date < T (within `max_stale_days`).
    Preserves NaNs so missing/NaN macro days never become 0 or stale-filled.
    """
    sub = macro_norm[macro_norm["series"] == series_name].copy()
    if sub.empty or target_dates.empty:
        return pd.Series(np.nan, index=target_dates.index, dtype=float)

    sub = sub.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    prev_close = sub["close"].shift(1).where(sub["close"].shift(1) > 0.0)
    curr_close = sub["close"].where(sub["close"] > 0.0)
    sub["ret_1d"] = curr_close / prev_close - 1.0
    sub["_dt"] = pd.to_datetime(sub["trade_date"])

    left = pd.DataFrame(
        {"_dt": pd.to_datetime(target_dates), "_orig_idx": target_dates.index}
    ).sort_values("_dt", kind="mergesort")

    merged = pd.merge_asof(
        left,
        sub[["_dt", "ret_1d"]],
        on="_dt",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=max_stale_days),
    )
    merged = merged.set_index("_orig_idx").reindex(target_dates.index)
    return merged["ret_1d"].astype(float)


def build_nifty_features(
    index_df: pd.DataFrame,
    panel: pd.DataFrame | None = None,
    flows_df: pd.DataFrame | None = None,
    macro_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build strictly point-in-time next-day NIFTY feature matrix indexed by
    predicted trading day `trade_date` = T (08:30 IST).
    """
    idx = _normalize_index_df(index_df)
    if idx.empty:
        return pd.DataFrame(columns=NIFTY_FEATURE_COLUMNS, index=pd.Index([], name="trade_date"))

    close = idx["close"].where(idx["close"] > 0.0)
    ret_1d = close / close.shift(1) - 1.0
    ret_5d = close / close.shift(5) - 1.0
    ret_20d = close / close.shift(20) - 1.0
    rsi_14 = rsi(close, 14)
    vol_20d = ret_1d.rolling(window=20, min_periods=20).std(ddof=1)
    ma50 = sma(close, 50).replace(0.0, np.nan)
    dist_ma50 = close / ma50 - 1.0

    # Shift Indian index features by 1 trading day so row T sees only <= T-1.
    prev_trading_date = idx["trade_date"].shift(1)

    const_df = _compute_constituent_features(panel)
    flows_z = _compute_flow_zscores(flows_df)
    macro_norm = _normalize_macro_df(macro_df)

    # INDIAVIX follows the Indian trading calendar (exact date match, no ffill) as of T-1.
    vix_sub = macro_norm[macro_norm["series"] == "INDIAVIX"]
    if vix_sub.empty:
        vix_level_t_minus_1 = pd.Series(np.nan, index=idx.index, dtype=float)
        vix_chg_t_minus_1 = pd.Series(np.nan, index=idx.index, dtype=float)
    else:
        vix_map = vix_sub.set_index("trade_date")["close"]
        vix_on_cal = idx["trade_date"].map(vix_map).astype(float)
        vix_on_cal = vix_on_cal.where(vix_on_cal > 0.0)
        vix_chg_on_cal = vix_on_cal / vix_on_cal.shift(1) - 1.0
        vix_level_t_minus_1 = vix_on_cal.shift(1)
        vix_chg_t_minus_1 = vix_chg_on_cal.shift(1)

    out = pd.DataFrame(
        {
            "nifty_ret_1d": ret_1d.shift(1),
            "nifty_ret_5d": ret_5d.shift(1),
            "nifty_ret_20d": ret_20d.shift(1),
            "nifty_rsi_14": rsi_14.shift(1),
            "nifty_vol_20d": vol_20d.shift(1),
            "nifty_dist_ma50": dist_ma50.shift(1),
            "const_vw_ret_1d": prev_trading_date.map(const_df["const_vw_ret_1d"]).astype(float),
            "breadth_1d": prev_trading_date.map(const_df["breadth_1d"]).astype(float),
            "breadth_5d": prev_trading_date.map(const_df["breadth_5d"]).astype(float),
            "fii_z_5d": prev_trading_date.map(flows_z["fii_z_5d"]).astype(float),
            "dii_z_5d": prev_trading_date.map(flows_z["dii_z_5d"]).astype(float),
            "indiavix_level": vix_level_t_minus_1.astype(float),
            "indiavix_chg_1d": vix_chg_t_minus_1.astype(float),
            "usdinr_ret_1d": _compute_strictly_prior_macro_return(
                idx["trade_date"], macro_norm, "USDINR"
            ),
            "brent_ret_1d": _compute_strictly_prior_macro_return(
                idx["trade_date"], macro_norm, "BRENT"
            ),
            "spx_ret_1d": _compute_strictly_prior_macro_return(
                idx["trade_date"], macro_norm, "SPX"
            ),
            "day_of_week": pd.to_datetime(idx["trade_date"]).dt.day_of_week.astype(int),
        }
    )
    out.index = pd.Index(idx["trade_date"], name="trade_date")
    out[NIFTY_FEATURE_COLUMNS] = out[NIFTY_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out[NIFTY_FEATURE_COLUMNS]


def make_nifty_target(index_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute y_up = (close_T > close_{T-1}) indexed by predicted trading day T.
    This is the ONLY place where shift(-1) is permitted.
    """
    idx = _normalize_index_df(index_df)
    if idx.empty:
        return pd.DataFrame(columns=["y_up"], index=pd.Index([], name="trade_date"))

    next_close = idx["close"].shift(-1)
    next_date = idx["trade_date"].shift(-1)
    valid = next_close.notna() & idx["close"].notna() & (idx["close"] > 0.0) & (next_close > 0.0)
    y_up = np.where(valid, (next_close > idx["close"]).astype(float), np.nan)

    out = pd.DataFrame({"trade_date": next_date, "y_up": y_up}).dropna(subset=["trade_date"])
    return out.set_index("trade_date")[["y_up"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="python -m src.nifty.features_nifty",
        description="Build and inspect the last N rows of the NIFTY next-day feature matrix.",
    )
    parser.add_argument("--tail", type=int, default=5, help="Number of trailing rows to print.")
    args = parser.parse_args()

    index_df = load_index()
    with DataStore() as store:
        panel = load_panel(store=store)
        flows_df = store.get_fii_dii()
        macro_df = store.get_macro()

    feats = build_nifty_features(index_df, panel, flows_df, macro_df)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(feats.tail(args.tail).to_string())
