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
    apply_temperature,
    decide_signal,
    expected_calibration_error,
    fit_calibrators,
    fit_temperature,
    prior_correct,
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


def test_prior_correct_rows_sum_to_one() -> None:
    rng = np.random.default_rng(7)
    raw = rng.dirichlet([2.0, 2.0, 2.0], size=500)
    priors = np.array([0.20, 0.55, 0.25])
    corrected = prior_correct(raw, priors)
    assert corrected.shape == raw.shape
    assert np.all(corrected >= 0.0) and np.all(corrected <= 1.0)
    assert np.allclose(corrected.sum(axis=1), 1.0, atol=1e-12)


def test_fit_temperature_on_already_calibrated_data_is_near_one() -> None:
    rng = np.random.default_rng(99)
    logits = rng.normal(0.0, 1.0, size=(5000, 3))
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in probs], dtype=int)

    t_fit = fit_temperature(y, probs)
    assert 0.9 <= t_fit <= 1.1


def test_decide_signal_never_returns_zero_prior_class() -> None:
    priors = np.array([0.0, 0.7, 0.3])
    p_cal = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.40, 0.45, 0.15],
            [0.30, 0.10, 0.60],
        ]
    )
    chosen, conf, edge = decide_signal(p_cal, priors)
    assert np.all(chosen != 0)
    assert np.allclose(conf, p_cal[np.arange(len(p_cal)), chosen], atol=1e-12)
    assert np.allclose(edge, p_cal[:, 2] - p_cal[:, 0], atol=1e-12)


def test_hold_prior_055_old_isotonic_collapses_sell_while_new_path_produces_sell() -> None:
    rng = np.random.default_rng(2026)
    priors = np.array([0.20, 0.55, 0.25])
    n = 3000

    # Mild directional signal under class_weight='balanced' (looks near-uniform around 1/3)
    # with HOLD dominant in true labels (0.55).
    signal = rng.normal(0.0, 0.20, size=n)
    true_logits = np.column_stack([
        np.log(priors[0]) - signal,
        np.log(priors[1]) + 0.0 * signal,
        np.log(priors[2]) + signal,
    ])
    true_logits -= true_logits.max(axis=1, keepdims=True)
    true_probs = np.exp(true_logits)
    true_probs /= true_probs.sum(axis=1, keepdims=True)
    y_cal = np.array([rng.choice(3, p=p) for p in true_probs], dtype=int)

    # Balanced-trained raw probabilities divide out true priors
    raw_unnorm = true_probs / priors[None, :]
    raw_cal = raw_unnorm / raw_unnorm.sum(axis=1, keepdims=True)

    # Generate independent test batch from same distribution
    sig_te = rng.normal(0.0, 0.20, size=n)
    te_logits = np.column_stack([
        np.log(priors[0]) - sig_te,
        np.log(priors[1]) + 0.0 * sig_te,
        np.log(priors[2]) + sig_te,
    ])
    te_logits -= te_logits.max(axis=1, keepdims=True)
    te_probs = np.exp(te_logits)
    te_probs /= te_probs.sum(axis=1, keepdims=True)
    raw_te_unnorm = te_probs / priors[None, :]
    raw_te = raw_te_unnorm / raw_te_unnorm.sum(axis=1, keepdims=True)

    # Old isotonic + argmax path collapses SELL predictions to 0
    calibrators = fit_calibrators(y_cal, raw_cal)
    p_iso = apply_calibrators(calibrators, raw_te)
    pred_iso = np.argmax(p_iso, axis=1)
    assert float(np.mean(pred_iso == 0)) == 0.0

    # New prior_correct -> fit_temperature -> decide_signal path recovers >= 3% SELL
    t_fit = fit_temperature(y_cal, prior_correct(raw_cal, priors))
    p_new = apply_temperature(prior_correct(raw_te, priors), t_fit)
    pred_new, conf_new, _ = decide_signal(p_new, priors)
    assert float(np.mean(pred_new == 0)) >= 0.03
    assert float(np.mean(pred_new == 2)) >= 0.03
    assert np.all((conf_new > 0.0) & (conf_new <= 1.0))
