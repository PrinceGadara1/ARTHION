"""
src/forecasting/lstm_data.py

Step 2.2-S6: Scale-free LSTM feature matrix, per-stock train-only scaler,
and lazy PyTorch sequence dataset (windows sliced on-the-fly per symbol).
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import settings
from src.forecasting.features import (
    FEATURE_COLUMNS,
    MAX_ABS_DAILY_RETURN,
    build_features,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

SCALE_FREE_OHLCV_COLUMNS = [
    "open_log_ratio",
    "high_log_ratio",
    "low_log_ratio",
    "close_log_ret",
    "volume_log_change",
]

LSTM_FEATURE_COLUMNS = SCALE_FREE_OHLCV_COLUMNS + list(FEATURE_COLUMNS)


def _normalize_ohlcv_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV panel so symbol/trade_date are columns sorted ascending."""
    required = {"symbol", "trade_date", "open", "high", "low", "close", "volume"}
    if panel is None or panel.empty:
        return pd.DataFrame(columns=["symbol", "trade_date", "open", "high", "low", "close", "volume"])

    if isinstance(panel.index, pd.MultiIndex) or panel.index.name in {"symbol", "trade_date"}:
        df = panel.reset_index()
    else:
        df = panel.copy()

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Panel missing required OHLCV columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    df = df.sort_values(["symbol", "trade_date"], kind="mergesort")
    df = df.drop_duplicates(subset=["symbol", "trade_date"], keep="last").reset_index(drop=True)
    return df


def _safe_log_ratio(numer: pd.Series, denom: pd.Series) -> pd.Series:
    """Compute log(numer / denom) where both are strictly positive, else NaN."""
    valid = (numer > 0.0) & (denom > 0.0)
    out = np.full(len(numer), np.nan, dtype=float)
    if valid.any():
        out[valid.to_numpy()] = np.log(numer[valid].to_numpy() / denom[valid].to_numpy())
    return pd.Series(out, index=numer.index, dtype=float)


def _compute_scale_free_ohlcv(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal scale-free OHLCV log ratios/changes for one symbol."""
    grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    prev_close = grp["close"].shift(1)
    prev_volume = grp["volume"].shift(1)

    vol_log = _safe_log_ratio(grp["volume"], prev_volume)
    both_zero_vol = (grp["volume"] == 0.0) & (prev_volume == 0.0)
    vol_log = vol_log.where(~both_zero_vol, 0.0)

    return pd.DataFrame(
        {
            "symbol": grp["symbol"],
            "trade_date": grp["trade_date"],
            "open_log_ratio": _safe_log_ratio(grp["open"], prev_close),
            "high_log_ratio": _safe_log_ratio(grp["high"], prev_close),
            "low_log_ratio": _safe_log_ratio(grp["low"], prev_close),
            "close_log_ret": _safe_log_ratio(grp["close"], prev_close),
            "volume_log_change": vol_log,
        }
    )


def build_lstm_features(
    panel: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
    *,
    max_abs_ret: float = MAX_ABS_DAILY_RETURN,
) -> pd.DataFrame:
    """
    Build strictly causal scale-free OHLCV + indicator features per (symbol, trade_date).
    Combines log ratios (open/high/low vs prev close, close log return, volume log change)
    with FEATURE_COLUMNS from src/forecasting/features.py.
    """
    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    df = _normalize_ohlcv_panel(panel)
    if df.empty:
        return pd.DataFrame(columns=LSTM_FEATURE_COLUMNS, index=empty_idx)

    ohlcv_parts = [_compute_scale_free_ohlcv(grp) for _, grp in df.groupby("symbol", sort=False)]
    sf_df = pd.concat(ohlcv_parts, ignore_index=True).set_index(["symbol", "trade_date"]).sort_index()

    ind_df = build_features(
        df,
        index_df=index_df,
        sector_map=sector_map,
        max_abs_ret=max_abs_ret,
    )
    if ind_df.empty:
        return pd.DataFrame(columns=LSTM_FEATURE_COLUMNS, index=empty_idx)

    combined = sf_df.join(ind_df, how="inner")[LSTM_FEATURE_COLUMNS].copy()
    combined = combined.replace([np.inf, -np.inf], np.nan)
    nan_mask = combined.isna().any(axis=1)
    n_dropped = int(nan_mask.sum())
    combined = combined.loc[~nan_mask].sort_index()

    logger.info(
        "build_lstm_features: aligned=%d | dropped_nan=%d | remaining=%d | n_features=%d",
        len(combined) + n_dropped,
        n_dropped,
        len(combined),
        len(LSTM_FEATURE_COLUMNS),
    )
    return combined


def _extract_symbol_series(df: pd.DataFrame) -> pd.Series:
    """Return normalized uppercase symbol Series aligned to df.index."""
    if isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
        raw = pd.Series(df.index.get_level_values("symbol"), index=df.index)
    elif df.index.name == "symbol":
        raw = pd.Series(df.index, index=df.index)
    elif "symbol" in df.columns:
        raw = df["symbol"]
    else:
        raise ValueError("DataFrame must have 'symbol' in index or columns")
    return raw.astype(str).str.strip().str.upper()


def _extract_symbol_and_date(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return normalized (symbol, trade_date) Series aligned to df.index."""
    sym = _extract_symbol_series(df)
    if isinstance(df.index, pd.MultiIndex) and "trade_date" in df.index.names:
        raw_dt = pd.Series(df.index.get_level_values("trade_date"), index=df.index)
    elif df.index.name == "trade_date":
        raw_dt = pd.Series(df.index, index=df.index)
    elif "trade_date" in df.columns:
        raw_dt = df["trade_date"]
    else:
        raise ValueError("DataFrame must have 'trade_date' in index or columns")
    dt = pd.to_datetime(raw_dt).dt.date
    return sym, dt


class PerStockScaler:
    """
    Per-symbol standardizer (zero mean, unit variance) fitted strictly on training rows.
    Supports JSON state save/load so test windows reuse the exact train statistics.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        *,
        eps: float = 1e-8,
        allow_unseen: bool = False,
    ) -> None:
        self.feature_cols: list[str] = list(feature_cols) if feature_cols is not None else []
        self.eps = float(eps)
        self.allow_unseen = bool(allow_unseen)
        self._stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._global_stats: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def is_fitted(self) -> bool:
        return len(self._stats) > 0

    @property
    def symbols(self) -> list[str]:
        return sorted(self._stats.keys())

    def get_stats(self, symbol: str) -> tuple[np.ndarray, np.ndarray]:
        """Return copies of (mean, std) arrays for *symbol*."""
        key = str(symbol).strip().upper()
        if key not in self._stats:
            raise KeyError(f"Symbol {key!r} not found in fitted PerStockScaler")
        mean, std = self._stats[key]
        return mean.copy(), std.copy()

    def _safe_mean_std(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0, ddof=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std >= self.eps), std, 1.0)
        return mean.astype(np.float64), std.astype(np.float64)

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: Sequence[str] | None = None,
    ) -> PerStockScaler:
        """Fit per-symbol mean and std using ONLY rows in *train_df*."""
        if train_df is None or train_df.empty:
            raise ValueError("train_df is empty; cannot fit PerStockScaler")

        if feature_cols is not None:
            cols = list(feature_cols)
        elif self.feature_cols:
            cols = list(self.feature_cols)
        else:
            cols = [c for c in train_df.columns if c not in {"symbol", "trade_date"}]

        missing = [c for c in cols if c not in train_df.columns]
        if missing:
            raise ValueError(f"train_df missing feature columns: {missing}")

        self.feature_cols = cols
        sym_series = _extract_symbol_series(train_df)
        values = train_df[cols].to_numpy(dtype=np.float64)

        self._stats = {}
        for sym in sym_series.unique():
            mask = (sym_series == sym).to_numpy()
            self._stats[sym] = self._safe_mean_std(values[mask])

        self._global_stats = self._safe_mean_std(values)
        logger.info(
            "PerStockScaler.fit: fitted %d symbols on %d train rows (%d features)",
            len(self._stats),
            len(train_df),
            len(self.feature_cols),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize *df* per symbol using fitted training statistics (never refits)."""
        if not self.is_fitted:
            raise RuntimeError("PerStockScaler must be fitted before calling transform()")
        if df is None or df.empty:
            return df.copy()

        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"df missing feature columns: {missing}")

        out = df.copy()
        sym_series = _extract_symbol_series(out)
        values = out[self.feature_cols].to_numpy(dtype=np.float64).copy()

        for sym in sym_series.unique():
            mask = (sym_series == sym).to_numpy()
            if sym in self._stats:
                mean, std = self._stats[sym]
            elif self.allow_unseen and self._global_stats is not None:
                logger.warning("PerStockScaler.transform: unseen symbol %s; using global train stats", sym)
                mean, std = self._global_stats
            else:
                raise KeyError(f"Symbol {sym!r} was not seen during PerStockScaler.fit()")
            values[mask] = (values[mask] - mean) / std

        out[self.feature_cols] = values
        return out

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        feature_cols: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fit on *train_df* and return standardized *train_df*."""
        return self.fit(train_df, feature_cols=feature_cols).transform(train_df)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler state to a JSON-compatible dictionary."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted PerStockScaler")
        return {
            "feature_cols": list(self.feature_cols),
            "eps": self.eps,
            "allow_unseen": self.allow_unseen,
            "stats": {
                sym: {"mean": mean.tolist(), "std": std.tolist()}
                for sym, (mean, std) in sorted(self._stats.items())
            },
            "global_stats": (
                {
                    "mean": self._global_stats[0].tolist(),
                    "std": self._global_stats[1].tolist(),
                }
                if self._global_stats is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> PerStockScaler:
        """Restore a PerStockScaler instance from a serialized state dictionary."""
        scaler = cls(
            feature_cols=state["feature_cols"],
            eps=state.get("eps", 1e-8),
            allow_unseen=state.get("allow_unseen", False),
        )
        scaler._stats = {
            sym: (
                np.asarray(vals["mean"], dtype=np.float64),
                np.asarray(vals["std"], dtype=np.float64),
            )
            for sym, vals in state["stats"].items()
        }
        g = state.get("global_stats")
        scaler._global_stats = (
            (np.asarray(g["mean"], dtype=np.float64), np.asarray(g["std"], dtype=np.float64))
            if g is not None
            else None
        )
        return scaler

    def save(self, path: str | Path) -> Path:
        """Save scaler state as JSON to *path*."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PerStockScaler:
        """Load scaler state from JSON at *path*."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _to_date(val: str | date | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, pd.Timestamp):
        return val
    return pd.Timestamp(val).date()


class SeqDataset(Dataset):
    """
    Lazy PyTorch Dataset that stores per-symbol 2D arrays and slices sequence
    windows in __getitem__ without materialising all N x SEQ_LEN x F tensors.

    A window ending at row t of symbol s uses rows [t - seq_len + 1 .. t] of
    the SAME symbol s and yields (x, y_up, y_ret).
    """

    def __init__(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        *,
        seq_len: int = settings.SEQ_LEN,
        feature_cols: Sequence[str] | None = None,
        target_up_col: str = "target_up",
        target_ret_col: str = "target_ret_next",
        valid_dates: Iterable[str | date | pd.Timestamp] | None = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if features is None or features.empty or targets is None or targets.empty:
            raise ValueError("features and targets must be non-empty")

        self.seq_len = int(seq_len)

        f_sym, f_dt = _extract_symbol_and_date(features)
        f_work = features.copy()
        f_work.index = pd.MultiIndex.from_arrays([f_sym, f_dt], names=["symbol", "trade_date"])
        f_work = f_work.drop(columns=[c for c in ("symbol", "trade_date") if c in f_work.columns])

        t_sym, t_dt = _extract_symbol_and_date(targets)
        t_work = targets.copy()
        t_work.index = pd.MultiIndex.from_arrays([t_sym, t_dt], names=["symbol", "trade_date"])
        t_work = t_work.drop(columns=[c for c in ("symbol", "trade_date") if c in t_work.columns])

        if target_up_col not in t_work.columns or target_ret_col not in t_work.columns:
            raise ValueError(
                f"targets must contain {target_up_col!r} and {target_ret_col!r}"
            )

        self.feature_cols = list(feature_cols) if feature_cols is not None else list(f_work.columns)
        missing_f = [c for c in self.feature_cols if c not in f_work.columns]
        if missing_f:
            raise ValueError(f"features missing columns: {missing_f}")

        common_idx = f_work.index.intersection(t_work.index).sort_values()
        if common_idx.empty:
            raise ValueError("No overlapping (symbol, trade_date) rows between features and targets")

        f_aligned = f_work.loc[common_idx, self.feature_cols]
        t_aligned = t_work.loc[common_idx, [target_up_col, target_ret_col]]

        valid_date_set: set[date] | None = (
            {_to_date(d) for d in valid_dates} if valid_dates is not None else None
        )

        self.symbols: list[str] = []
        self._symbol_features: list[torch.Tensor] = []
        self._symbol_y_up: list[torch.Tensor] = []
        self._symbol_y_ret: list[torch.Tensor] = []
        self._symbol_dates: list[list[date]] = []
        self._samples: list[tuple[int, int]] = []

        sym_level = common_idx.get_level_values("symbol")
        dt_level = common_idx.get_level_values("trade_date")

        for sym in sym_level.unique():
            mask = sym_level == sym
            x_np = f_aligned.loc[mask].to_numpy(dtype=np.float32)
            y_up_np = t_aligned.loc[mask, target_up_col].to_numpy(dtype=np.float32)
            y_ret_np = t_aligned.loc[mask, target_ret_col].to_numpy(dtype=np.float32)
            dates_list = list(dt_level[mask])

            n_rows = len(x_np)
            if n_rows < self.seq_len:
                continue

            sym_idx = len(self.symbols)
            self.symbols.append(sym)
            self._symbol_features.append(torch.from_numpy(np.ascontiguousarray(x_np)))
            self._symbol_y_up.append(torch.from_numpy(np.ascontiguousarray(y_up_np)))
            self._symbol_y_ret.append(torch.from_numpy(np.ascontiguousarray(y_ret_np)))
            self._symbol_dates.append(dates_list)

            row_finite = np.isfinite(x_np).all(axis=1)
            # Rolling window validity: all seq_len rows ending at t must be finite.
            win_valid_count = np.convolve(
                row_finite.astype(np.int32),
                np.ones(self.seq_len, dtype=np.int32),
                mode="full",
            )[:n_rows]
            target_finite = np.isfinite(y_up_np) & np.isfinite(y_ret_np)

            for t in range(self.seq_len - 1, n_rows):
                if win_valid_count[t] != self.seq_len or not target_finite[t]:
                    continue
                if valid_date_set is not None and dates_list[t] not in valid_date_set:
                    continue
                self._samples.append((sym_idx, t))

        logger.info(
            "SeqDataset: symbols=%d | windows=%d | seq_len=%d | n_features=%d",
            len(self.symbols),
            len(self._samples),
            self.seq_len,
            self.n_features,
        )

    @property
    def n_features(self) -> int:
        return len(self.feature_cols)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sym_idx, end_pos = self._samples[idx]
        start_pos = end_pos - self.seq_len + 1
        x = self._symbol_features[sym_idx][start_pos : end_pos + 1]
        y_up = self._symbol_y_up[sym_idx][end_pos]
        y_ret = self._symbol_y_ret[sym_idx][end_pos]
        return x, y_up, y_ret

    def get_sample_meta(self, idx: int) -> tuple[str, date]:
        """Return (symbol, trade_date) corresponding to the window end row t."""
        sym_idx, end_pos = self._samples[idx]
        return self.symbols[sym_idx], self._symbol_dates[sym_idx][end_pos]

    def sample_index(self) -> pd.MultiIndex:
        """Return a (symbol, trade_date) MultiIndex aligned with dataset order."""
        metas = [self.get_sample_meta(i) for i in range(len(self._samples))]
        if not metas:
            return pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
        syms, dts = zip(*metas)
        return pd.MultiIndex.from_arrays([list(syms), list(dts)], names=["symbol", "trade_date"])


if __name__ == "__main__":
    rng = np.random.default_rng(settings.RANDOM_SEED)
    dates = pd.bdate_range("2023-01-02", periods=120)
    rows = []
    for sym, base in (("RELIANCE", 2500.0), ("TCS", 3400.0)):
        closes = base * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(dates))))
        for d, c in zip(dates, closes):
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d.date(),
                    "open": c * (1.0 + rng.normal(0.0, 0.003)),
                    "high": c * (1.0 + abs(rng.normal(0.0, 0.006))),
                    "low": c * (1.0 - abs(rng.normal(0.0, 0.006))),
                    "close": c,
                    "volume": float(rng.integers(100_000, 1_000_000)),
                }
            )
    demo_panel = pd.DataFrame(rows)
    from src.forecasting.features import align_features_and_targets, make_targets

    feats = build_lstm_features(demo_panel)
    targs = make_targets(demo_panel)
    x_al, y_al = align_features_and_targets(feats, targs)
    cutoff = sorted(x_al.index.get_level_values("trade_date").unique())[50]
    train_mask = x_al.index.get_level_values("trade_date") <= cutoff
    scaler = PerStockScaler().fit(x_al.loc[train_mask])
    ds = SeqDataset(scaler.transform(x_al.loc[~train_mask]), y_al.loc[~train_mask], seq_len=10)
    x0, yu0, yr0 = ds[0]
    print(f"Demo windows={len(ds)}, x_shape={tuple(x0.shape)}, y_up={yu0.item()}, y_ret={yr0.item():.5f}")
