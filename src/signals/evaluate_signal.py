"""
src/signals/evaluate_signal.py

Step 2.3-S4: Evaluation metrics and deterministic baselines for 3-class signals
(0=SELL, 1=HOLD, 2=BUY).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from config import settings

CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = {0: "SELL", 1: "HOLD", 2: "BUY"}


def mean_fwd_ret_by_predicted_class(
    y_pred: Sequence[int] | np.ndarray,
    fwd_ret: Sequence[float] | pd.Series | np.ndarray,
    dates: Sequence[Any] | pd.Series | pd.Index,
) -> dict[str, dict[str, float | int]]:
    """
    Compute mean forward return per predicted class by averaging across symbols
    within each date first, then averaging across dates.
    """
    df = pd.DataFrame(
        {
            "pred": np.asarray(y_pred, dtype=int),
            "fwd_ret": np.asarray(fwd_ret, dtype=float),
            "trade_date": list(dates),
        }
    )
    df = df.dropna(subset=["fwd_ret"])

    out: dict[str, dict[str, float | int]] = {}
    for cls in CLASS_LABELS:
        cls_name = CLASS_NAMES[cls]
        sub = df.loc[df["pred"] == cls]
        if sub.empty:
            out[cls_name] = {"mean_ret": float("nan"), "n_preds": 0, "n_dates": 0}
        else:
            daily_means = sub.groupby("trade_date", sort=True)["fwd_ret"].mean()
            out[cls_name] = {
                "mean_ret": float(daily_means.mean()),
                "n_preds": int(len(sub)),
                "n_dates": int(len(daily_means)),
            }
    return out


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    *,
    fwd_ret: Sequence[float] | pd.Series | np.ndarray | None = None,
    dates: Sequence[Any] | pd.Series | pd.Index | None = None,
    y_pred: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute per-class P/R/F1, macro-F1, balanced accuracy, accuracy, multi_logloss,
    counts + row-normalised 3x3 confusion matrix, and optional date-clustered mean_fwd_ret.
    Uses `argmax(proba)` when `y_pred` is None.
    """
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected proba shape (n, 3), got {p.shape}")
    if len(yt) != len(p):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(proba)={len(p)}")

    if y_pred is None:
        yp = np.argmax(p, axis=1).astype(int)
    else:
        yp = np.asarray(y_pred, dtype=int)
        if len(yp) != len(yt):
            raise ValueError(f"Length mismatch: len(y_pred)={len(yp)} != len(y_true)={len(yt)}")
    prec, rec, f1, support = precision_recall_fscore_support(
        yt, yp, labels=CLASS_LABELS, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls in enumerate(CLASS_LABELS):
        per_class[CLASS_NAMES[cls]] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    cm_counts = confusion_matrix(yt, yp, labels=CLASS_LABELS)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm_counts / np.where(row_sums > 0, row_sums, 1), 0.0)

    # Normalize probabilities safely for log_loss without mutating caller array.
    row_tot = p.sum(axis=1, keepdims=True)
    p_safe = np.where(row_tot > 0, p / np.where(row_tot > 0, row_tot, 1.0), 1.0 / 3.0)
    p_safe = np.clip(p_safe, 1e-15, 1.0 - 1e-15)
    p_safe = p_safe / p_safe.sum(axis=1, keepdims=True)

    result: dict[str, Any] = {
        "n_samples": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "multi_logloss": float(log_loss(yt, p_safe, labels=CLASS_LABELS)),
        "per_class": per_class,
        "confusion_counts": cm_counts,
        "confusion_norm": cm_norm,
        "y_pred": yp,
    }

    if fwd_ret is not None and dates is not None:
        result["mean_fwd_ret_by_pred"] = mean_fwd_ret_by_predicted_class(yp, fwd_ret, dates)

    return result


def baseline_always_hold_proba(n_samples: int) -> np.ndarray:
    """Probability matrix predicting HOLD (class 1) for every sample."""
    proba = np.zeros((n_samples, 3), dtype=float)
    proba[:, 1] = 1.0
    return proba


def baseline_prior_random(
    y_train: Sequence[int] | np.ndarray,
    n_samples: int,
    *,
    seed: int = settings.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (y_pred_random, prior_proba_matrix) sampled from empirical training priors.
    """
    yt = np.asarray(y_train, dtype=int)
    counts = np.array([np.sum(yt == cls) for cls in CLASS_LABELS], dtype=float)
    priors = counts / counts.sum() if counts.sum() > 0 else np.full(3, 1.0 / 3.0)

    rng = np.random.default_rng(seed)
    sampled = rng.choice(CLASS_LABELS, size=n_samples, p=priors)
    proba = np.zeros((n_samples, 3), dtype=float)
    proba[np.arange(n_samples), sampled] = 1.0
    return sampled, proba


def baseline_trend_rule_proba(X: pd.DataFrame) -> np.ndarray:
    """
    Deterministic trend rule:
      BUY  (2) if ma20_vs_ma50 > 0 and ma50_vs_ma200 > 0
      SELL (0) if ma20_vs_ma50 < 0 and ma50_vs_ma200 < 0
      HOLD (1) otherwise
    """
    ma20_50 = X["ma20_vs_ma50"].to_numpy(dtype=float)
    ma50_200 = X["ma50_vs_ma200"].to_numpy(dtype=float)

    pred = np.ones(len(X), dtype=int)
    pred[(ma20_50 > 0.0) & (ma50_200 > 0.0)] = 2
    pred[(ma20_50 < 0.0) & (ma50_200 < 0.0)] = 0

    proba = np.zeros((len(X), 3), dtype=float)
    proba[np.arange(len(X)), pred] = 1.0
    return proba
