"""
tests/test_calibrate.py

Synthetic unit tests for Step 2.3-S6 probability calibration and ECE
(`src/signals/calibrate.py`).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.signals.calibrate import (
    apply_calibrators,
    expected_calibration_error,
    fit_calibrators,
    reliability_table,
)


def test_ece_near_zero_for_perfectly_calibrated_data() -> None:
    # Construct exact empirical match inside bins:
    # - 1000 samples with top prob 0.55 and 550 correct (55.0% accuracy)
    # - 1000 samples with top prob 0.85 and 850 correct (85.0% accuracy)
    p_low = np.tile([0.225, 0.55, 0.225], (1000, 1))
    y_low = np.array([1] * 550 + [0] * 450, dtype=int)

    p_high = np.tile([0.075, 0.075, 0.85], (1000, 1))
    y_high = np.array([2] * 850 + [1] * 150, dtype=int)

    proba = np.vstack([p_low, p_high])
    y_true = np.concatenate([y_low, y_high])

    ece = expected_calibration_error(y_true, proba, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-12)


def test_ece_large_for_overconfident_data() -> None:
    rng = np.random.default_rng(42)
    n = 1500
    # Model claims 95% confidence in class 2, but true labels are uniform (33% accuracy)
    proba = np.tile([0.025, 0.025, 0.95], (n, 1))
    y_true = rng.integers(0, 3, size=n)

    ece = expected_calibration_error(y_true, proba, n_bins=10)
    assert ece > 0.55


def _sample_miscalibrated_3class(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    logits = rng.normal(0.0, 1.0, size=(n, 3))
    exp_true = np.exp(logits - logits.max(axis=1, keepdims=True))
    true_probs = exp_true / exp_true.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in true_probs], dtype=int)

    # Overconfident / miscalibrated scores (temperature T = 0.25)
    sharp_logits = logits / 0.25
    exp_sharp = np.exp(sharp_logits - sharp_logits.max(axis=1, keepdims=True))
    raw_proba = exp_sharp / exp_sharp.sum(axis=1, keepdims=True)
    return y, raw_proba


def test_isotonic_reduces_ece_and_outputs_sum_to_one() -> None:
    rng = np.random.default_rng(123)
    y_cal, proba_cal = _sample_miscalibrated_3class(rng, 2500)
    y_test, proba_test = _sample_miscalibrated_3class(rng, 2500)

    ece_before = expected_calibration_error(y_test, proba_test, n_bins=10)
    calibrators = fit_calibrators(y_cal, proba_cal)
    proba_after = apply_calibrators(calibrators, proba_test)

    assert proba_after.shape == proba_test.shape
    assert np.all(proba_after >= 0.0) and np.all(proba_after <= 1.0)
    assert np.allclose(proba_after.sum(axis=1), 1.0, atol=1e-12)

    ece_after = expected_calibration_error(y_test, proba_after, n_bins=10)
    assert ece_after < ece_before

    rel = reliability_table(y_test, proba_after, n_bins=10)
    assert len(rel) == 10
    assert rel["ece_contrib"].sum() == pytest.approx(ece_after, abs=1e-12)
