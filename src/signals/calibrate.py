"""
src/signals/calibrate.py

Step 2.3-S6: Hand-written one-vs-rest isotonic probability calibration,
expected calibration error (ECE) on top-label probability, and reliability tables.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.utils.logger import get_logger

logger = get_logger(__name__)

SIGNAL_CLASSES = (0, 1, 2)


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
) -> pd.DataFrame:
    """
    Compute top-label reliability diagram statistics across `n_bins` equal-width
    confidence bins in [0, 1].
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
    confidences = np.clip(np.max(p, axis=1), 0.0, 1.0) if n_samples > 0 else np.empty(0, dtype=float)
    predictions = np.argmax(p, axis=1) if n_samples > 0 else np.empty(0, dtype=int)
    correct = (predictions == yt).astype(float) if n_samples > 0 else np.empty(0, dtype=float)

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
) -> float:
    """
    Compute top-label Expected Calibration Error (ECE) from scratch over `n_bins`
    equal-width bins in [0, 1]:
        ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(yt) == 0:
        if p.ndim == 2 and len(p) == 0:
            return float("nan")
    table = reliability_table(yt, p, n_bins=n_bins)
    return float(table["ece_contrib"].sum())
