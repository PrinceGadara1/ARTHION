"""
src/forecasting/features.py

Step 2.2-S3: Strictly causal feature engineering and target construction.
Reuses sma, rsi, macd, bollinger from src/analytics/indicators.py.
shift(-1) is allowed ONLY inside make_targets(), and targets never live in
the feature frame.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from config import settings
from src.analytics.indicators import bollinger, macd, rsi, sma
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_COLUMNS = [
    "ma5",
    "ma20",
    "ma50",
    "rsi_14",
    "macd",
    "macd_hist",
    "bb_position",
    "vol_change_20d",
    "ret_1d",
    "ret_5d",
    "vol_20d",
    "day_of_week",
    "month",
    "sector_ret_1d",
    "nifty_ret_1d",
]

TARGET_COLUMNS = ["target_ret_next", "target_up"]
MAX_ABS_DAILY_RETURN = 0.20


def _ensure_panel_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Normalize panel so 'symbol' and 'trade_date' are regular columns sorted ascending."""
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["symbol", "trade_date", "close", "volume"])

    df = panel.reset_index() if isinstance(panel.index, pd.MultiIndex) or panel.index.name in {"symbol", "trade_date"} else panel.copy()
    required = {"symbol", "trade_date", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Panel missing required columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce").astype(float)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype(float)
    df = df.sort_values(["symbol", "trade_date"], kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last").reset_index(drop=True)
    return df


def _compute_symbol_features(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute per-symbol backward-looking technical and return features."""
    grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    close = grp["close"]
    volume = grp["volume"]

    ma5_val = sma(close, 5).replace(0.0, np.nan)
    ma20_val = sma(close, 20).replace(0.0, np.nan)
    ma50_val = sma(close, 50).replace(0.0, np.nan)

    rsi_14 = rsi(close, 14)
    macd_df = macd(close, fast=12, slow=26, signal_period=9)
    bb_df = bollinger(close, window=20, num_std=2.0)

    bb_width = bb_df["bb_upper"] - bb_df["bb_lower"]
    bb_pos = np.where(
        bb_width > 0.0,
        (close - bb_df["bb_lower"]) / bb_width,
        np.where(bb_df["bb_middle"].notna(), 0.5, np.nan),
    )

    vol_ma20 = volume.rolling(window=20, min_periods=20).mean()
    vol_change = np.where(
        vol_ma20 > 0.0,
        volume / vol_ma20 - 1.0,
        np.where(vol_ma20.notna(), 0.0, np.nan),
    )

    prev_1 = close.shift(1).replace(0.0, np.nan)
    prev_5 = close.shift(5).replace(0.0, np.nan)
    ret_1d = close / prev_1 - 1.0
    ret_5d = close / prev_5 - 1.0
    vol_20d = ret_1d.rolling(window=20, min_periods=20).std(ddof=1)

    dt_series = pd.to_datetime(grp["trade_date"])

    return pd.DataFrame(
        {
            "symbol": grp["symbol"],
            "trade_date": grp["trade_date"],
            "ma5": close / ma5_val - 1.0,
            "ma20": close / ma20_val - 1.0,
            "ma50": close / ma50_val - 1.0,
            "rsi_14": rsi_14,
            "macd": macd_df["macd"],
            "macd_hist": macd_df["macd_hist"],
            "bb_position": bb_pos,
            "vol_change_20d": vol_change,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "vol_20d": vol_20d,
            "day_of_week": dt_series.dt.day_of_week.astype(int),
            "month": dt_series.dt.month.astype(int),
        }
    )


def _compute_sector_peer_return(
    frame: pd.DataFrame,
    sector_map: dict[str, str],
) -> pd.Series:
    """
    Compute same-day mean ret_1d across sector peers EXCLUDING self.
    Returns 0.0 where a symbol has no sector mapping or no valid peers on that date.
    """
    sector_col = frame["symbol"].map(sector_map)
    valid_ret = frame["ret_1d"].where(sector_col.notna() & frame["ret_1d"].notna())

    tmp = pd.DataFrame(
        {
            "trade_date": frame["trade_date"],
            "sector": sector_col,
            "ret_1d": valid_ret,
        },
        index=frame.index,
    )
    grp = tmp.groupby(["trade_date", "sector"], dropna=True)["ret_1d"]
    sec_sum = grp.transform("sum")
    sec_cnt = grp.transform("count")

    has_self = tmp["ret_1d"].notna()
    peer_cnt = np.where(has_self, sec_cnt - 1, sec_cnt)
    peer_sum = np.where(has_self, sec_sum - tmp["ret_1d"], sec_sum)

    peer_mean = np.where(peer_cnt > 0, peer_sum / np.where(peer_cnt > 0, peer_cnt, 1), 0.0)
    return pd.Series(peer_mean, index=frame.index, dtype=float)


def _compute_nifty_return(
    trade_dates: pd.Series,
    index_df: pd.DataFrame | None,
) -> pd.Series:
    """Align 1-day NIFTY index return to panel trade_dates."""
    if index_df is None or index_df.empty:
        return pd.Series(0.0, index=trade_dates.index, dtype=float)

    idx_work = index_df.copy()
    if "trade_date" not in idx_work.columns and idx_work.index.name == "trade_date":
        idx_work = idx_work.reset_index()

    idx_work["trade_date"] = pd.to_datetime(idx_work["trade_date"]).dt.date
    idx_work["close"] = pd.to_numeric(idx_work["close"], errors="coerce").astype(float)
    idx_work = idx_work.dropna(subset=["trade_date", "close"])
    idx_work = idx_work.sort_values("trade_date", kind="mergesort").drop_duplicates("trade_date", keep="last")
    idx_work["nifty_ret_1d"] = idx_work["close"] / idx_work["close"].shift(1).replace(0.0, np.nan) - 1.0

    ret_map = idx_work.set_index("trade_date")["nifty_ret_1d"]
    return trade_dates.map(ret_map).astype(float)


def build_features(
    panel: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
    *,
    max_abs_ret: float = MAX_ABS_DAILY_RETURN,
) -> pd.DataFrame:
    """
    Build strictly backward-looking daily features per symbol, add peer sector
    and NIFTY index returns, drop warm-up/NaN rows and |ret_1d| > 20% rows.
    Never includes target columns.
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    df = _ensure_panel_columns(panel)
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=empty_idx)

    sector_lookup = sector_map if sector_map is not None else settings.NIFTY_50_SECTORS

    per_symbol_parts = [_compute_symbol_features(grp) for _, grp in df.groupby("symbol", sort=False)]
    feat_df = pd.concat(per_symbol_parts, ignore_index=True)

    feat_df["sector_ret_1d"] = _compute_sector_peer_return(feat_df, sector_lookup)
    feat_df["nifty_ret_1d"] = _compute_nifty_return(feat_df["trade_date"], index_df)

    feat_df[FEATURE_COLUMNS] = feat_df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    total_rows = len(feat_df)
    nan_mask = feat_df[FEATURE_COLUMNS].isna().any(axis=1)
    n_warmup_nan = int(nan_mask.sum())
    feat_df = feat_df.loc[~nan_mask].copy()

    jump_mask = feat_df["ret_1d"].abs() > max_abs_ret
    n_jump_dropped = int(jump_mask.sum())
    feat_df = feat_df.loc[~jump_mask].copy()

    logger.info(
        "build_features: input=%d | dropped_warmup_nan=%d | dropped_ret_gt_%.0f%%=%d | remaining=%d",
        total_rows,
        n_warmup_nan,
        max_abs_ret * 100,
        n_jump_dropped,
        len(feat_df),
    )

    return feat_df.set_index(["symbol", "trade_date"])[FEATURE_COLUMNS].sort_index()


def make_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute next-day forward return (target_ret_next) and direction (target_up)
    per symbol. This is the ONLY function permitted to call shift(-1).
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    df = _ensure_panel_columns(panel)
    if df.empty:
        return pd.DataFrame(columns=TARGET_COLUMNS, index=empty_idx)

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        next_close = grp["close"].shift(-1)
        ret_next = np.where(
            grp["close"] > 0.0,
            next_close / grp["close"] - 1.0,
            np.nan,
        )
        target_up = np.where(
            pd.notna(ret_next),
            (ret_next > 0.0).astype(float),
            np.nan,
        )
        parts.append(
            pd.DataFrame(
                {
                    "symbol": grp["symbol"],
                    "trade_date": grp["trade_date"],
                    "target_ret_next": ret_next,
                    "target_up": target_up,
                }
            )
        )

    out = pd.concat(parts, ignore_index=True)
    return out.set_index(["symbol", "trade_date"])[TARGET_COLUMNS].sort_index()


def align_features_and_targets(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    max_abs_ret: float = MAX_ABS_DAILY_RETURN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inner-align feature and target frames on (symbol, trade_date), dropping rows
    with missing targets or |ret_1d| / |target_ret_next| > max_abs_ret.
    Returns (X_aligned, y_aligned) separately so targets never enter features.
    """
    common_idx = features.index.intersection(targets.index)
    X = features.loc[common_idx].copy()
    y = targets.loc[common_idx].copy()

    nan_target_mask = y[TARGET_COLUMNS].isna().any(axis=1)
    n_nan_targets = int(nan_target_mask.sum())

    feat_jump_mask = X["ret_1d"].abs() > max_abs_ret
    target_jump_mask = y["target_ret_next"].abs() > max_abs_ret
    keep_mask = (~nan_target_mask) & (~feat_jump_mask) & (~target_jump_mask)

    n_target_jumps = int((~nan_target_mask & target_jump_mask).sum())
    n_feat_jumps = int((~nan_target_mask & feat_jump_mask).sum())

    logger.info(
        "align_features_and_targets: aligned=%d | dropped_nan_targets=%d | dropped_ret_1d_gt_%.0f%%=%d | dropped_target_ret_gt_%.0f%%=%d | final=%d",
        len(common_idx),
        n_nan_targets,
        max_abs_ret * 100,
        n_feat_jumps,
        max_abs_ret * 100,
        n_target_jumps,
        int(keep_mask.sum()),
    )

    return X.loc[keep_mask], y.loc[keep_mask]
