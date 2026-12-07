"""
src/forecasting/xgb_model.py

Step 2.2-S5: Pooled XGBoost classifier (next-day direction) and regressor
(next-day return) designed as a fit_predict_fn for walkforward.run_walk_forward.
Uses strong regularisation and chronological early stopping on the last 10%
of training dates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 20,
    "reg_lambda": 5.0,
    "reg_alpha": 0.5,
    "tree_method": "hist",
    "early_stopping_rounds": 30,
    "importance_type": "gain",
    "n_jobs": 4,
    "random_state": settings.RANDOM_SEED,
}


def _extract_dates(df: pd.DataFrame) -> pd.Series:
    """Return trade_date series aligned to df.index."""
    if isinstance(df.index, pd.MultiIndex) and "trade_date" in df.index.names:
        return pd.Series(df.index.get_level_values("trade_date"), index=df.index)
    if "trade_date" in df.columns:
        return df["trade_date"]
    raise ValueError("DataFrame must have 'trade_date' in index or columns")


def split_chronological_val(
    train_df: pd.DataFrame,
    val_frac: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split *train_df* chronologically by unique trade_date so the last
    *val_frac* of training dates serves as the early-stopping validation slice
    across all symbols.
    """
    dates = _extract_dates(train_df)
    unique_dates = sorted(set(dates))
    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 distinct training dates for chronological validation split")

    n_val = max(1, int(round(len(unique_dates) * val_frac)))
    n_val = min(n_val, len(unique_dates) - 1)
    val_date_set = set(unique_dates[-n_val:])

    is_val = dates.isin(val_date_set)
    fit_df = train_df.loc[~is_val]
    val_df = train_df.loc[is_val]
    return fit_df, val_df


def extract_gain_importance(model: XGBClassifier | XGBRegressor, feature_cols: list[str]) -> dict[str, float]:
    """Return per-feature gain importance dictionary covering all feature_cols."""
    raw = model.get_booster().get_score(importance_type="gain")
    return {col: float(raw.get(col, 0.0)) for col in feature_cols}


def fit_xgb_pair(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    target_up_col: str = "target_up",
    target_ret_col: str = "target_ret_next",
    val_frac: float = 0.10,
    shuffle_labels: bool = False,
    seed: int = settings.RANDOM_SEED,
    xgb_params: dict[str, Any] | None = None,
) -> tuple[XGBClassifier, XGBRegressor]:
    """
    Fit a pooled XGBClassifier + XGBRegressor pair with chronological early stopping.
    If *shuffle_labels* is True (Break 1), permutes training labels inside the window.
    """
    params = {**DEFAULT_XGB_PARAMS, "random_state": seed}
    if xgb_params:
        params.update(xgb_params)

    work_train = train_df.copy()
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(work_train))
        work_train[target_up_col] = work_train[target_up_col].to_numpy()[perm]
        work_train[target_ret_col] = work_train[target_ret_col].to_numpy()[perm]

    fit_df, val_df = split_chronological_val(work_train, val_frac=val_frac)

    X_fit = fit_df[feature_cols]
    y_fit_up = fit_df[target_up_col].astype(int)
    y_fit_ret = fit_df[target_ret_col].astype(float)

    X_val = val_df[feature_cols]
    y_val_up = val_df[target_up_col].astype(int)
    y_val_ret = val_df[target_ret_col].astype(float)

    clf_params = {**params, "eval_metric": "logloss"}
    reg_params = {**params, "eval_metric": "rmse"}

    # Guard against single-class validation slice on tiny synthetic windows
    if y_val_up.nunique() < 2 or y_fit_up.nunique() < 2:
        clf_params.pop("early_stopping_rounds", None)
        clf = XGBClassifier(**clf_params)
        clf.fit(X_fit, y_fit_up, verbose=False)
    else:
        clf = XGBClassifier(**clf_params)
        clf.fit(X_fit, y_fit_up, eval_set=[(X_val, y_val_up)], verbose=False)

    reg = XGBRegressor(**reg_params)
    reg.fit(X_fit, y_fit_ret, eval_set=[(X_val, y_val_ret)], verbose=False)

    return clf, reg


def xgb_fit_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    target_up_col: str = "target_up",
    target_ret_col: str = "target_ret_next",
    close_col: str = "close",
    val_frac: float = 0.10,
    shuffle_labels: bool = False,
    seed: int = settings.RANDOM_SEED,
    xgb_params: dict[str, Any] | None = None,
    importance_collector: list[dict[str, float]] | None = None,
) -> pd.DataFrame:
    """
    fit_predict_fn compatible with walkforward.run_walk_forward.
    Returns DataFrame with prob_up, pred_ret, and pred_close (when close present).
    """
    clf, reg = fit_xgb_pair(
        train_df,
        feature_cols,
        target_up_col=target_up_col,
        target_ret_col=target_ret_col,
        val_frac=val_frac,
        shuffle_labels=shuffle_labels,
        seed=seed,
        xgb_params=xgb_params,
    )

    if importance_collector is not None:
        importance_collector.append(extract_gain_importance(clf, feature_cols))

    X_test = test_df[feature_cols]
    prob_up = clf.predict_proba(X_test)[:, 1]
    pred_ret = reg.predict(X_test)

    out = pd.DataFrame(
        {
            "prob_up": prob_up.astype(float),
            "pred_ret": pred_ret.astype(float),
        },
        index=test_df.index,
    )
    if close_col in test_df.columns:
        out["pred_close"] = test_df[close_col].astype(float) * (1.0 + out["pred_ret"])

    return out
