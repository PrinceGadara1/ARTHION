"""
src/signals/lgbm_model.py

Step 2.3-S4: LightGBM 3-class signal classifier (0=SELL, 1=HOLD, 2=BUY).
Passes NaN features natively through LightGBM without imputation.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

SIGNAL_CLASSES = (0, 1, 2)

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "num_leaves": 15,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "verbosity": -1,
    "n_jobs": settings.LGBM_NUM_THREADS,
}


def fit_lgbm(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    params: dict[str, Any] | None = None,
    class_weight: str | dict[int, float] | None = "balanced",
    seed: int = settings.RANDOM_SEED,
) -> lgb.LGBMClassifier:
    """
    Fit a conservative LightGBM multiclass classifier.
    `class_weight` may be "balanced", None, or an explicit {class: weight} mapping.
    """
    if class_weight is not None and not isinstance(class_weight, dict) and class_weight != "balanced":
        raise ValueError(f"Unsupported class_weight={class_weight!r}; expected 'balanced', None, or dict")

    y_arr = np.asarray(y, dtype=int)
    if len(X) == 0 or len(y_arr) == 0:
        raise ValueError("Cannot fit LightGBM on empty X or y")
    if len(X) != len(y_arr):
        raise ValueError(f"Length mismatch: len(X)={len(X)} != len(y)={len(y_arr)}")

    cfg = dict(DEFAULT_LGBM_PARAMS)
    if params:
        cfg.update(params)
    cfg["objective"] = "multiclass"
    cfg["num_class"] = 3
    cfg["random_state"] = seed
    cfg.setdefault("n_jobs", settings.LGBM_NUM_THREADS)
    cfg.setdefault("verbosity", -1)

    model = lgb.LGBMClassifier(class_weight=class_weight, **cfg)
    model.fit(X, y_arr)
    logger.info(
        "fit_lgbm: rows=%d cols=%d class_weight=%s n_estimators=%s num_leaves=%s",
        len(y_arr),
        X.shape[1],
        class_weight,
        cfg.get("n_estimators"),
        cfg.get("num_leaves"),
    )
    return model


def predict_proba(
    model: lgb.LGBMClassifier,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """
    Predict class probabilities of shape (n_samples, 3) in strict [SELL=0, HOLD=1, BUY=2] order.
    """
    if len(X) == 0:
        return np.empty((0, 3), dtype=float)

    raw_proba = np.asarray(model.predict_proba(X), dtype=float)
    classes = list(getattr(model, "classes_", SIGNAL_CLASSES))
    if classes == list(SIGNAL_CLASSES) and raw_proba.shape[1] == 3:
        return raw_proba

    out = np.zeros((len(X), 3), dtype=float)
    for col_idx, cls in enumerate(classes):
        cls_int = int(cls)
        if cls_int in SIGNAL_CLASSES:
            out[:, cls_int] = raw_proba[:, col_idx]
    return out
