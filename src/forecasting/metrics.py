"""
src/forecasting/metrics.py

Step 2.2-S4: Forecast accuracy, classification, date-clustered bootstrap CI,
annualised Sharpe ratio, and transaction-cost-adjusted return metrics.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from config import settings


def directional_accuracy(
    y_true: Sequence[float] | pd.Series | np.ndarray,
    y_pred: Sequence[float] | pd.Series | np.ndarray,
) -> float:
    """
    Fraction of observations where predicted direction (> 0) matches actual (> 0).
    Works identically for {0, 1} labels and signed returns.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean((yt > 0.0) == (yp > 0.0)))


def mae(
    y_true: Sequence[float] | pd.Series | np.ndarray,
    y_pred: Sequence[float] | pd.Series | np.ndarray,
) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def rmse(
    y_true: Sequence[float] | pd.Series | np.ndarray,
    y_pred: Sequence[float] | pd.Series | np.ndarray,
) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def up_class_metrics(
    y_true: Sequence[float] | pd.Series | np.ndarray,
    y_pred: Sequence[float] | pd.Series | np.ndarray,
) -> dict[str, Any]:
    """
    Precision, recall, and confusion counts for the positive ('up', > 0) class.
    """
    yt = np.asarray(y_true, dtype=float) > 0.0
    yp = np.asarray(y_pred, dtype=float) > 0.0

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def bootstrap_ci(
    dates: Sequence[Any] | pd.Series | np.ndarray,
    values: Sequence[float] | pd.Series | np.ndarray,
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = settings.RANDOM_SEED,
    by_date: bool = True,
) -> tuple[float, float, float]:
    """
    Compute (point_estimate, ci_low, ci_high) via block bootstrap over unique dates.
    Resampling by date preserves cross-sectional correlation across stocks on
    the same trading day; set by_date=False only for Break 2 comparison.
    """
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")

    point_est = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    alpha = 1.0 - ci
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    if by_date:
        df = pd.DataFrame({"date": list(dates), "val": vals})
        grouped = df.groupby("date", sort=False)["val"].agg(["sum", "count"])
        sums = grouped["sum"].to_numpy(dtype=float)
        counts = grouped["count"].to_numpy(dtype=float)
        n_dates = len(sums)
        if n_dates == 0:
            return float("nan"), float("nan"), float("nan")

        idx = rng.integers(0, n_dates, size=(n_boot, n_dates))
        boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    else:
        n_rows = len(vals)
        idx = rng.integers(0, n_rows, size=(n_boot, n_rows))
        boot_means = vals[idx].mean(axis=1)

    low, high = np.percentile(boot_means, [q_low, q_high])
    return point_est, float(low), float(high)


def sharpe_annualised(
    daily_returns: Sequence[float] | pd.Series | np.ndarray,
    *,
    risk_free_annual: float = settings.RISK_FREE_RATE_ANNUAL,
    trading_days: int = settings.TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute annualised Sharpe ratio matching compute_sharpe_ratio conventions:
    excess daily returns over (risk_free_annual / trading_days), scaled by sqrt(trading_days).
    Returns 0.0 when volatility is zero or fewer than 2 finite observations exist.
    """
    ret = pd.Series(daily_returns, dtype=float).dropna()
    if len(ret) < 2:
        return 0.0

    rf_daily = risk_free_annual / trading_days
    excess = ret - rf_daily
    std = float(excess.std(ddof=1))
    if std == 0.0 or np.isnan(std):
        return 0.0

    return float((excess.mean() / std) * np.sqrt(trading_days))


def net_returns_after_costs(
    positions: Sequence[float] | pd.Series | np.ndarray,
    returns: Sequence[float] | pd.Series | np.ndarray,
    cost_bps: float = settings.COST_BPS_PER_SIDE,
) -> np.ndarray:
    """
    Compute daily portfolio/strategy returns net of one-way transaction costs:
        net_t = pos_t * ret_t - |pos_t - pos_{t-1}| * (cost_bps / 10_000)
    with initial position assumed flat (0.0) before index 0.
    """
    pos = np.asarray(positions, dtype=float)
    ret = np.asarray(returns, dtype=float)
    if len(pos) != len(ret):
        raise ValueError(f"Length mismatch: positions={len(pos)}, returns={len(ret)}")
    if len(pos) == 0:
        return np.array([], dtype=float)

    prev_pos = np.concatenate(([0.0], pos[:-1]))
    turnover = np.abs(pos - prev_pos)
    costs = turnover * (float(cost_bps) / 10_000.0)
    return pos * ret - costs
