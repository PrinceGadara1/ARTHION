"""
src/signals/calibrate.py

Step 2.3-S6 / F3: Probability calibration (prior-shift + temperature scaling, plus
one-vs-rest isotonic), lift-based signal decision rule, expected calibration error
(ECE), and reliability tables.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from src.utils.logger import get_logger

logger = get_logger(__name__)

SIGNAL_CLASSES = (0, 1, 2)


def compute_class_priors(y_train: Sequence[int] | np.ndarray) -> np.ndarray:
    """Compute empirical class priors in strict [SELL=0, HOLD=1, BUY=2] order."""
    yt = np.asarray(y_train, dtype=int)
    if len(yt) == 0:
        raise ValueError("Cannot compute class priors from empty y_train")
    counts = np.array([np.sum(yt == cls) for cls in SIGNAL_CLASSES], dtype=float)
    total = float(counts.sum())
    if total <= 0.0:
        raise ValueError("y_train contains no valid signal classes (0, 1, 2)")
    return counts / total


def prior_correct(
    raw_proba: np.ndarray,
    train_priors: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """
    Undo `class_weight='balanced'` uniform-prior distortion by multiplying each
    probability column by its empirical training prior and renormalising (zero fitted params).
    """
    p_arr = np.asarray(raw_proba, dtype=float)
    priors = np.asarray(train_priors, dtype=float)
    if priors.shape != (3,) or np.any(priors < 0.0) or float(priors.sum()) <= 0.0:
        raise ValueError(f"Expected non-negative train_priors of shape (3,) with sum > 0, got {priors!r}")
    if len(p_arr) == 0:
        return np.empty((0, 3), dtype=float)
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected raw_proba shape (n, 3), got {p_arr.shape}")

    priors_norm = priors / float(priors.sum())
    scaled = np.clip(p_arr, 0.0, None) * priors_norm[None, :]
    row_sums = scaled.sum(axis=1, keepdims=True)
    pos = row_sums[:, 0] > 0.0
    out = np.empty_like(scaled, dtype=float)
    out[pos] = scaled[pos] / row_sums[pos]
    if not np.all(pos):
        out[~pos] = priors_norm
    return out


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling: softmax(log(p) / T)."""
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    p_arr = np.asarray(proba, dtype=float)
    if len(p_arr) == 0:
        return np.empty((0, 3), dtype=float)
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected proba shape (n, 3), got {p_arr.shape}")

    log_p = np.log(np.clip(p_arr, 1e-15, 1.0))
    scaled = log_p / t
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def fit_temperature(
    y_cal: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    bounds: tuple[float, float] = (0.5, 5.0),
) -> float:
    """
    Fit one scalar temperature T in `bounds` by minimising multiclass log-loss
    on `(y_cal, proba)` using `scipy.optimize.minimize_scalar`.
    """
    y_arr = np.asarray(y_cal, dtype=int)
    p_arr = np.asarray(proba, dtype=float)
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected proba shape (n, 3), got {p_arr.shape}")
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        raise ValueError(f"Invalid lengths: len(y_cal)={len(y_arr)}, len(proba)={len(p_arr)}")
    if not np.all(np.isin(y_arr, SIGNAL_CLASSES)):
        raise ValueError("y_cal must contain only classes in {0, 1, 2}")

    log_p = np.log(np.clip(p_arr, 1e-15, 1.0))
    row_idx = np.arange(len(y_arr))

    def _nll(temp: float) -> float:
        scaled = log_p / float(temp)
        scaled -= scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(probs[row_idx, y_arr], 1e-15, 1.0))))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    t_opt = float(res.x)
    logger.info(
        "fit_temperature: fitted T=%.4f (nll=%.4f) on %d samples",
        t_opt,
        float(res.fun),
        len(y_arr),
    )
    return t_opt


def decide_signal(
    p_cal: np.ndarray,
    priors: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Lift-over-base-rate decision rule:
      - chosen class = argmax_k (p_cal[k] / priors[k]), ignoring any class with prior == 0
      - confidence   = p_cal[chosen]
      - edge         = p_buy - p_sell = p_cal[:, 2] - p_cal[:, 0]
    Returns `(pred_classes, confidence, edge)`.
    """
    p_arr = np.asarray(p_cal, dtype=float)
    priors_arr = np.asarray(priors, dtype=float)
    if priors_arr.shape != (3,) or np.any(priors_arr < 0.0) or float(priors_arr.sum()) <= 0.0:
        raise ValueError(f"Expected non-negative priors of shape (3,) with sum > 0, got {priors_arr!r}")
    if len(p_arr) == 0:
        empty_i = np.empty(0, dtype=int)
        empty_f = np.empty(0, dtype=float)
        return empty_i, empty_f, empty_f
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected p_cal shape (n, 3), got {p_arr.shape}")

    lift = np.full_like(p_arr, -np.inf, dtype=float)
    pos_mask = priors_arr > 0.0
    lift[:, pos_mask] = p_arr[:, pos_mask] / priors_arr[None, pos_mask]

    chosen = np.argmax(lift, axis=1).astype(int)
    confidence = p_arr[np.arange(len(p_arr)), chosen].astype(float)
    edge = (p_arr[:, 2] - p_arr[:, 0]).astype(float)
    return chosen, confidence, edge


def fit_calibrators(
    y_cal: Sequence[int] | np.ndarray,
    proba_cal: np.ndarray,
) -> dict[int, IsotonicRegression]:
    """
    Fit one-vs-rest `IsotonicRegression(out_of_bounds='clip')` per class (0=SELL, 1=HOLD, 2=BUY).
    """
    y_arr = np.asarray(y_cal, dtype=int)
    p_arr = np.asarray(proba_cal, dtype=float)
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected proba_cal shape (n, 3), got {p_arr.shape}")
    if len(y_arr) == 0 or len(y_arr) != len(p_arr):
        raise ValueError(f"Invalid lengths: len(y_cal)={len(y_arr)}, len(proba_cal)={len(p_arr)}")

    calibrators: dict[int, IsotonicRegression] = {}
    for cls in SIGNAL_CLASSES:
        y_bin = (y_arr == cls).astype(float)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_arr[:, cls], y_bin)
        calibrators[cls] = iso

    logger.info("fit_calibrators: fitted 3 one-vs-rest isotonic regressors on %d samples", len(y_arr))
    return calibrators


def apply_calibrators(
    calibrators: Mapping[int, IsotonicRegression],
    proba: np.ndarray,
) -> np.ndarray:
    """
    Apply per-class isotonic regressors and renormalise each row so probabilities sum to 1.0.
    Falls back to uniform [1/3, 1/3, 1/3] on any row whose calibrated sum is 0.
    """
    p_arr = np.asarray(proba, dtype=float)
    if len(p_arr) == 0:
        return np.empty((0, 3), dtype=float)
    if p_arr.ndim != 2 or p_arr.shape[1] != 3:
        raise ValueError(f"Expected proba shape (n, 3), got {p_arr.shape}")
    for cls in SIGNAL_CLASSES:
        if cls not in calibrators:
            raise KeyError(f"Missing calibrator for class {cls}")

    calibrated = np.column_stack([calibrators[cls].predict(p_arr[:, cls]) for cls in SIGNAL_CLASSES])
    calibrated = np.clip(calibrated, 0.0, 1.0)
    row_sums = calibrated.sum(axis=1, keepdims=True)
    zero_mask = row_sums[:, 0] <= 0.0

    out = np.where(row_sums > 0.0, calibrated / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / 3.0)
    if np.any(zero_mask):
        out[zero_mask] = 1.0 / 3.0
    return out


def reliability_table(
    y_true: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
    y_pred: Sequence[int] | np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Compute chosen-class reliability diagram statistics across `n_bins` equal-width
    confidence bins in [0, 1]. Uses `argmax(proba)` when `y_pred` is None.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or p.shape[1] < 1:
        raise ValueError(f"Expected 2D probability array, got {p.shape}")
    if len(yt) != len(p):
        raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(proba)={len(p)}")

    n_samples = len(yt)
    if n_samples > 0:
        if y_pred is None:
            predictions = np.argmax(p, axis=1).astype(int)
            confidences = np.clip(np.max(p, axis=1), 0.0, 1.0)
        else:
            predictions = np.asarray(y_pred, dtype=int)
            if len(predictions) != n_samples:
                raise ValueError(f"Length mismatch: len(y_pred)={len(predictions)} != len(proba)={n_samples}")
            confidences = np.clip(p[np.arange(n_samples), predictions], 0.0, 1.0)
        correct = (predictions == yt).astype(float)
    else:
        confidences = np.empty(0, dtype=float)
        predictions = np.empty(0, dtype=int)
        correct = np.empty(0, dtype=float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []

    for i in range(n_bins):
        low = float(edges[i])
        high = float(edges[i + 1])
        if n_samples == 0:
            in_bin = np.zeros(0, dtype=bool)
        elif i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            mean_conf = float(np.mean(confidences[in_bin]))
            acc = float(np.mean(correct[in_bin]))
            abs_gap = abs(acc - mean_conf)
            frac = float(count / n_samples)
            contrib = float(frac * abs_gap)
        else:
            mean_conf = float("nan")
            acc = float("nan")
            abs_gap = float("nan")
            frac = 0.0
            contrib = 0.0

        rows.append(
            {
                "bin_lower": low,
                "bin_upper": high,
                "bin_midpoint": 0.5 * (low + high),
                "count": count,
                "fraction": frac,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "abs_gap": abs_gap,
                "ece_contrib": contrib,
            }
        )

    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
    y_pred: Sequence[int] | np.ndarray | None = None,
) -> float:
    """
    Compute chosen-class Expected Calibration Error (ECE) over `n_bins`
    equal-width bins in [0, 1]:
        ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(yt) == 0:
        if p.ndim == 2 and len(p) == 0:
            return float("nan")
    table = reliability_table(yt, p, n_bins=n_bins, y_pred=y_pred)
    return float(table["ece_contrib"].sum())
