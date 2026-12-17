"""
src/nifty/run_nifty.py

Step 2.4-S9: Honest expanding-window walk-forward evaluation and daily inference
for next-day NIFTY 50 direction (XGBoost 5-seed ensemble + prior-year sigmoid
calibration + baselines + SHAP drivers).

Run walk-forward evaluation & write reports/nifty/nifty_eval.md:
    python -m src.nifty.run_nifty
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import settings
from src.database.data_store import DataStore
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.metrics import bootstrap_ci
from src.forecasting.registry import DEFAULT_MODELS_DIR, list_versions, load_latest, save_model
from src.forecasting.walkforward import walk_forward_splits
from src.forecasting.xgb_model import split_chronological_val
from src.nifty.features_nifty import (
    NIFTY_FEATURE_COLUMNS,
    build_nifty_features,
    make_nifty_target,
)
from src.signals.calibrate import expected_calibration_error, reliability_table
from src.utils.logger import get_logger

logger = get_logger(__name__)

NIFTY_MODEL_NAME = "nifty_xgb"
TEST_YEARS: tuple[int, ...] = tuple(range(2019, 2027))
ENSEMBLE_SEEDS: tuple[int, ...] = tuple(settings.RANDOM_SEED + i for i in range(5))
CALENDAR_FEATURES: frozenset[str] = frozenset({"day_of_week"})
REPORT_PATH = settings.PROJECT_ROOT / "reports" / "nifty" / "nifty_eval.md"

_BASE_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "tree_method": "hist",
    "early_stopping_rounds": 30,
    "eval_metric": "logloss",
    "n_jobs": 4,
}

NIFTY_XGB_GRID: list[dict[str, Any]] = [
    {"max_depth": 2, "min_child_weight": 25, "reg_lambda": 10.0, "reg_alpha": 1.0, "subsample": 0.7, "colsample_bytree": 0.7, "learning_rate": 0.03},
    {"max_depth": 2, "min_child_weight": 40, "reg_lambda": 20.0, "reg_alpha": 2.0, "subsample": 0.7, "colsample_bytree": 0.6, "learning_rate": 0.02},
    {"max_depth": 2, "min_child_weight": 15, "reg_lambda": 5.0,  "reg_alpha": 0.5, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03},
    {"max_depth": 3, "min_child_weight": 30, "reg_lambda": 15.0, "reg_alpha": 1.5, "subsample": 0.7, "colsample_bytree": 0.7, "learning_rate": 0.02},
    {"max_depth": 3, "min_child_weight": 50, "reg_lambda": 25.0, "reg_alpha": 2.5, "subsample": 0.6, "colsample_bytree": 0.6, "learning_rate": 0.02},
    {"max_depth": 1, "min_child_weight": 30, "reg_lambda": 15.0, "reg_alpha": 1.0, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03},
]


def _to_date(val: Any) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return pd.Timestamp(val).date()


def assemble_nifty_dataset(
    index_df: pd.DataFrame,
    panel: pd.DataFrame | None = None,
    flows_df: pd.DataFrame | None = None,
    macro_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build aligned feature + target DataFrame indexed by predicted day `trade_date`,
    dropping initial warm-up rows where core NIFTY technicals are NaN.
    """
    feats = build_nifty_features(index_df, panel, flows_df, macro_df)
    targets = make_nifty_target(index_df)
    common = feats.index.intersection(targets.index)
    joined = feats.loc[common].copy()
    joined["y_up"] = targets.loc[common, "y_up"]
    core_cols = ["nifty_ret_1d", "nifty_ret_20d", "nifty_rsi_14", "nifty_vol_20d", "nifty_dist_ma50", "y_up"]
    joined = joined.dropna(subset=core_cols).sort_index()
    joined["y_up"] = joined["y_up"].astype(int)
    return joined


def yearly_expanding_splits(
    dates: Iterable[date | str | pd.Timestamp],
    *,
    years: Iterable[int] = TEST_YEARS,
    gap: int = 1,
) -> list[tuple[int, list[date], list[date]]]:
    """
    Produce expanding-window (year, train_dates, test_dates) folds using
    `walkforward.walk_forward_splits` with embargo >= `gap` trading days.
    """
    unique_dates = sorted({_to_date(d) for d in dates if pd.notna(d)})
    if not unique_dates:
        return []

    eff_gap = max(1, int(gap))
    folds: list[tuple[int, list[date], list[date]]] = []
    for yr in years:
        try:
            gen = list(
                walk_forward_splits(
                    unique_dates,
                    test_start=f"{yr}-01-01",
                    test_end=f"{yr}-12-31",
                    retrain_every=500,
                    gap=eff_gap,
                    train_window=max(10_000, len(unique_dates) + 10),
                )
            )
        except ValueError:
            continue
        for train_d, test_d in gen:
            if len(train_d) >= 20 and len(test_d) >= 1:
                folds.append((int(yr), train_d, test_d))
    return folds


def _fit_single_xgb(
    fit_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    params: dict[str, Any],
    seed: int,
) -> XGBClassifier:
    X_fit = fit_df[feature_cols]
    y_fit = fit_df["y_up"].astype(int)
    X_val = val_df[feature_cols]
    y_val = val_df["y_up"].astype(int)

    clf_params = {**_BASE_XGB_PARAMS, **params, "random_state": seed}
    if y_val.nunique() < 2 or y_fit.nunique() < 2:
        clf_params.pop("early_stopping_rounds", None)
        clf = XGBClassifier(**clf_params)
        clf.fit(X_fit, y_fit, verbose=False)
    else:
        clf = XGBClassifier(**clf_params)
        clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return clf


def fit_xgb_ensemble(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    params: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = ENSEMBLE_SEEDS,
    val_frac: float = 0.10,
    shuffle_labels: bool = False,
) -> list[XGBClassifier]:
    """Fit a 5-seed shallow regularised XGBClassifier ensemble."""
    chosen_params = dict(params or NIFTY_XGB_GRID[0])
    work = train_df.copy()
    if "trade_date" not in work.columns:
        work["trade_date"] = work.index

    if shuffle_labels:
        rng = np.random.default_rng(seeds[0])
        work["y_up"] = rng.permutation(work["y_up"].to_numpy())

    fit_df, val_df = split_chronological_val(work, val_frac=val_frac)
    return [
        _fit_single_xgb(fit_df, val_df, feature_cols, chosen_params, seed)
        for seed in seeds
    ]


def predict_xgb_ensemble(
    clfs: list[XGBClassifier],
    X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ensemble mean prob_up and cross-seed std prob_std (>= 0)."""
    probs = np.vstack([clf.predict_proba(X[feature_cols])[:, 1] for clf in clfs])
    return np.mean(probs, axis=0).astype(float), np.std(probs, axis=0, ddof=0).astype(float)


def fit_sigmoid_calibrator(
    raw_prob_up: np.ndarray,
    y_true: np.ndarray,
) -> LogisticRegression | None:
    """Fit Platt sigmoid calibrator on logit(raw_prob_up) -> y_true."""
    yt = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(raw_prob_up, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(yt) < 20 or len(np.unique(yt)) < 2:
        return None
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, yt)
    return lr


def apply_sigmoid_calibrator(
    calibrator: LogisticRegression | None,
    raw_prob_up: np.ndarray,
) -> np.ndarray:
    """Apply Platt sigmoid calibrator (no-op if calibrator is None)."""
    p = np.clip(np.asarray(raw_prob_up, dtype=float), 1e-6, 1.0 - 1e-6)
    if calibrator is None:
        return p
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    return np.clip(calibrator.predict_proba(logits)[:, 1], 1e-6, 1.0 - 1e-6)


def select_best_config_on_tune_window(
    dataset_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    tune_end: str = settings.SIGNAL_TUNE_END,
    gap: int = 1,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Evaluate the 6 shallow XGBoost configs strictly on `trade_date <= tune_end`
    and return (best_params, tuning_summary_df).
    """
    cutoff = _to_date(tune_end)
    tune_df = dataset_df.loc[pd.Index(dataset_df.index).map(_to_date) <= cutoff].copy()
    if tune_df.empty:
        return dict(NIFTY_XGB_GRID[0]), pd.DataFrame()

    tune_dates = [_to_date(d) for d in tune_df.index]
    tune_years = sorted({d.year for d in tune_dates})
    folds = yearly_expanding_splits(tune_dates, years=tune_years[1:], gap=gap)

    if not folds:
        # Fallback for shorter synthetic windows: 2 chronological expanding folds inside tune_df
        mid_idx = max(25, len(tune_dates) // 2)
        if mid_idx < len(tune_dates) - 5:
            raw_splits = list(
                walk_forward_splits(
                    tune_dates,
                    test_start=tune_dates[mid_idx],
                    test_end=tune_dates[-1],
                    retrain_every=max(10, (len(tune_dates) - mid_idx) // 2),
                    gap=max(1, gap),
                    train_window=len(tune_dates),
                )
            )
            folds = [(d_te[0].year, d_tr, d_te) for d_tr, d_te in raw_splits if len(d_tr) >= 20]

    if not folds:
        return dict(NIFTY_XGB_GRID[0]), pd.DataFrame()

    records: list[dict[str, Any]] = []
    for cfg_idx, cfg in enumerate(NIFTY_XGB_GRID):
        all_y: list[np.ndarray] = []
        all_p: list[np.ndarray] = []
        for _, train_d, test_d in folds:
            tr_df = tune_df.loc[train_d]
            te_df = tune_df.loc[test_d]
            clfs = fit_xgb_ensemble(tr_df, feature_cols, params=cfg, seeds=(settings.RANDOM_SEED,))
            p_up, _ = predict_xgb_ensemble(clfs, te_df, feature_cols)
            all_y.append(te_df["y_up"].to_numpy(dtype=int))
            all_p.append(p_up)

        y_cat = np.concatenate(all_y)
        p_cat = np.clip(np.concatenate(all_p), 1e-15, 1.0 - 1e-15)
        ll = float(log_loss(y_cat, p_cat, labels=[0, 1]))
        auc = float(roc_auc_score(y_cat, p_cat)) if len(np.unique(y_cat)) > 1 else float("nan")
        acc = float(accuracy_score(y_cat, (p_cat >= 0.5).astype(int)))
        records.append(
            {
                "config_id": cfg_idx,
                "log_loss": ll,
                "roc_auc": auc,
                "accuracy": acc,
                **cfg,
            }
        )

    summary = pd.DataFrame(records).sort_values(["log_loss", "roc_auc"], ascending=[True, False]).reset_index(drop=True)
    best_idx = int(summary.iloc[0]["config_id"])
    logger.info(
        "NIFTY tune (<= %s): selected config #%d (log_loss=%.4f, auc=%.4f)",
        tune_end,
        best_idx,
        float(summary.iloc[0]["log_loss"]),
        float(summary.iloc[0]["roc_auc"]),
    )
    return dict(NIFTY_XGB_GRID[best_idx]), summary


def _compute_binary_metrics(
    dates: list[date],
    y_true: np.ndarray,
    prob_up: np.ndarray,
    pred: np.ndarray,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(pred, dtype=int)
    p = np.clip(np.asarray(prob_up, dtype=float), 1e-15, 1.0 - 1e-15)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
    auc = float(roc_auc_score(yt, p)) if len(np.unique(yt)) > 1 else float("nan")
    brier = float(brier_score_loss(yt, p))
    ll = float(log_loss(yt, p, labels=[0, 1]))

    always_up_acc = float(np.mean(yt == 1))
    diff_vals = (yp == yt).astype(float) - (yt == 1).astype(float)
    diff_mean, ci_low, ci_high = bootstrap_ci(
        dates,
        diff_vals,
        n_boot=1000,
        ci=0.95,
        seed=settings.RANDOM_SEED,
        by_date=True,
    )
    return {
        "n": int(len(yt)),
        "always_up_acc": always_up_acc,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": auc,
        "brier": brier,
        "log_loss": ll,
        "acc_minus_always_up": float(diff_mean),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _extract_shap_matrix(clfs: list[XGBClassifier], X: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Compute ensemble-averaged SHAP matrix (n_rows, n_features) for class 1 (UP)."""
    mats: list[np.ndarray] = []
    X_in = X[feature_cols]
    for clf in clfs:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_in)
        if isinstance(sv, list):
            arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float)
        else:
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        mats.append(arr)
    return np.mean(np.stack(mats, axis=0), axis=0)


def compute_shap_drivers_for_row(
    clfs: list[XGBClassifier],
    x_row_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Extract top-k SHAP drivers for one prediction row using F4 exclusion rules:
    never cite NaN features or calendar features (`day_of_week`), and emit a
    footnote when calendar share >= 25% of total |SHAP|.
    """
    shap_vec = _extract_shap_matrix(clfs, x_row_df, feature_cols)[0]
    abs_total = float(np.sum(np.abs(shap_vec)))
    row_vals = x_row_df[feature_cols].iloc[0]

    cal_abs = sum(
        abs(float(shap_vec[i]))
        for i, col in enumerate(feature_cols)
        if col in CALENDAR_FEATURES
    )
    calendar_share = (cal_abs / abs_total) if abs_total > 0.0 else 0.0

    candidates: list[tuple[float, str, float, float]] = []
    for i, col in enumerate(feature_cols):
        if col in CALENDAR_FEATURES:
            continue
        val = row_vals[col]
        if pd.isna(val):
            continue
        s_val = float(shap_vec[i])
        candidates.append((abs(s_val), col, float(val), s_val))

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_drivers = [
        {
            "feature": col,
            "value": round(val, 6),
            "shap": round(s_val, 6),
            "direction": "up" if s_val >= 0.0 else "down",
        }
        for _, col, val, s_val in candidates[:top_k]
    ]
    calendar_note = (
        f"Calendar timing accounted for {calendar_share:.0%} of total |SHAP| and is excluded from top drivers."
        if calendar_share >= 0.25
        else None
    )
    return {
        "top_drivers": top_drivers,
        "calendar_share": round(calendar_share, 4),
        "calendar_note": calendar_note,
    }


def _fit_predict_logreg_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=settings.RANDOM_SEED)),
        ]
    )
    pipe.fit(train_df[feature_cols], train_df["y_up"].astype(int))
    return pipe.predict_proba(test_df[feature_cols])[:, 1].astype(float)


def run_walkforward_evaluation(
    dataset_df: pd.DataFrame,
    feature_cols: list[str] = NIFTY_FEATURE_COLUMNS,
    *,
    years: Iterable[int] = TEST_YEARS,
    gap: int = 1,
    shuffle_labels: bool = False,
    report_path: Path | None = REPORT_PATH,
    models_dir: Path | None = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """
    Execute expanding-window walk-forward evaluation across `years`, compare
    against baselines, compute reliability & SHAP tables, optionally write
    `nifty_eval.md`, and optionally save the final 5-seed ensemble.
    """
    best_params, tune_df = select_best_config_on_tune_window(dataset_df, list(feature_cols), gap=gap)
    folds = yearly_expanding_splits(dataset_df.index, years=years, gap=gap)
    if not folds:
        raise ValueError("No valid walk-forward folds could be constructed from dataset")

    oos_rows: list[pd.DataFrame] = []
    shap_chunks: list[np.ndarray] = []
    per_year_metrics: list[dict[str, Any]] = []

    prior_raw_probs: np.ndarray | None = None
    prior_y: np.ndarray | None = None

    for yr, train_d, test_d in folds:
        tr_df = dataset_df.loc[train_d]
        te_df = dataset_df.loc[test_d]

        clfs = fit_xgb_ensemble(
            tr_df,
            list(feature_cols),
            params=best_params,
            seeds=ENSEMBLE_SEEDS,
            shuffle_labels=shuffle_labels,
        )
        raw_p, p_std = predict_xgb_ensemble(clfs, te_df, list(feature_cols))

        calibrator = (
            fit_sigmoid_calibrator(prior_raw_probs, prior_y)
            if prior_raw_probs is not None and prior_y is not None
            else None
        )
        cal_p = apply_sigmoid_calibrator(calibrator, raw_p)
        prior_raw_probs = raw_p
        prior_y = te_df["y_up"].to_numpy(dtype=int)

        lr_p = _fit_predict_logreg_baseline(tr_df, te_df, list(feature_cols))
        prev_dir_pred = (te_df["nifty_ret_1d"].to_numpy(dtype=float) > 0.0).astype(int)
        prev_dir_p = np.where(prev_dir_pred == 1, 0.55, 0.45)
        always_up_rate = float(tr_df["y_up"].mean())
        always_up_p = np.full(len(te_df), always_up_rate, dtype=float)

        fold_dates = [_to_date(d) for d in te_df.index]
        y_te = te_df["y_up"].to_numpy(dtype=int)
        xgb_pred = (cal_p >= 0.5).astype(int)
        lr_pred = (lr_p >= 0.5).astype(int)

        m_xgb = _compute_binary_metrics(fold_dates, y_te, cal_p, xgb_pred)
        m_lr = _compute_binary_metrics(fold_dates, y_te, lr_p, lr_pred)
        m_prev = _compute_binary_metrics(fold_dates, y_te, prev_dir_p, prev_dir_pred)

        per_year_metrics.append(
            {
                "year": yr,
                "n": m_xgb["n"],
                "always_up_acc": m_xgb["always_up_acc"],
                "xgb_acc": m_xgb["accuracy"],
                "xgb_bal_acc": m_xgb["balanced_accuracy"],
                "xgb_auc": m_xgb["roc_auc"],
                "xgb_brier": m_xgb["brier"],
                "xgb_logloss": m_xgb["log_loss"],
                "xgb_edge": m_xgb["acc_minus_always_up"],
                "xgb_ci_low": m_xgb["ci_low"],
                "xgb_ci_high": m_xgb["ci_high"],
                "logreg_acc": m_lr["accuracy"],
                "logreg_auc": m_lr["roc_auc"],
                "prev_day_acc": m_prev["accuracy"],
            }
        )

        shap_chunks.append(_extract_shap_matrix(clfs, te_df, list(feature_cols)))

        oos_rows.append(
            pd.DataFrame(
                {
                    "trade_date": fold_dates,
                    "year": yr,
                    "y_up": y_te,
                    "raw_prob_up": raw_p,
                    "cal_prob_up": cal_p,
                    "prob_std": p_std,
                    "xgb_pred": xgb_pred,
                    "logreg_prob_up": lr_p,
                    "logreg_pred": lr_pred,
                    "prev_day_pred": prev_dir_pred,
                    "prev_day_prob": prev_dir_p,
                    "always_up_prob": always_up_p,
                }
            )
        )

    oos_df = pd.concat(oos_rows, ignore_index=True)
    all_dates = oos_df["trade_date"].tolist()
    y_all = oos_df["y_up"].to_numpy(dtype=int)

    overall_models = {
        "XGBoost (calibrated)": _compute_binary_metrics(
            all_dates, y_all, oos_df["cal_prob_up"].to_numpy(), oos_df["xgb_pred"].to_numpy()
        ),
        "XGBoost (raw)": _compute_binary_metrics(
            all_dates, y_all, oos_df["raw_prob_up"].to_numpy(), (oos_df["raw_prob_up"].to_numpy() >= 0.5).astype(int)
        ),
        "Logistic Regression (scaled)": _compute_binary_metrics(
            all_dates, y_all, oos_df["logreg_prob_up"].to_numpy(), oos_df["logreg_pred"].to_numpy()
        ),
        "Previous-Day Direction": _compute_binary_metrics(
            all_dates, y_all, oos_df["prev_day_prob"].to_numpy(), oos_df["prev_day_pred"].to_numpy()
        ),
        "Always-Up": _compute_binary_metrics(
            all_dates, y_all, oos_df["always_up_prob"].to_numpy(), np.ones_like(y_all)
        ),
    }

    cal_p_all = oos_df["cal_prob_up"].to_numpy()
    proba_2col = np.column_stack([1.0 - cal_p_all, cal_p_all])
    rel_df = reliability_table(y_all, proba_2col, n_bins=10)
    ece = expected_calibration_error(y_all, proba_2col, n_bins=10)

    shap_all = np.vstack(shap_chunks)
    mean_abs_shap = np.mean(np.abs(shap_all), axis=0)
    shap_top10 = (
        pd.DataFrame({"feature": list(feature_cols), "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    xgb_overall = overall_models["XGBoost (calibrated)"]
    if xgb_overall["ci_low"] > 0.0:
        verdict = (
            f"Positive edge over always-up: +{xgb_overall['acc_minus_always_up']:.2%} "
            f"(95% CI [{xgb_overall['ci_low']:+.2%}, {xgb_overall['ci_high']:+.2%}])."
        )
    else:
        verdict = (
            f"No edge over always-up: {xgb_overall['acc_minus_always_up']:+.2%} "
            f"(95% CI [{xgb_overall['ci_low']:+.2%}, {xgb_overall['ci_high']:+.2%}] includes zero; "
            f"ROC-AUC={xgb_overall['roc_auc']:.3f})."
        )

    saved_path: Path | None = None
    if models_dir is not None and not shuffle_labels:
        final_clfs = fit_xgb_ensemble(dataset_df, list(feature_cols), params=best_params, seeds=ENSEMBLE_SEEDS)
        final_cal = fit_sigmoid_calibrator(oos_df["raw_prob_up"].to_numpy(), y_all)
        version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
        saved_path = save_model(
            NIFTY_MODEL_NAME,
            version,
            {"clfs": final_clfs, "calibrator": final_cal},
            feature_cols=list(feature_cols),
            train_date_range=(str(dataset_df.index.min()), str(dataset_df.index.max())),
            seed=settings.RANDOM_SEED,
            headline_metrics={
                "accuracy": xgb_overall["accuracy"],
                "roc_auc": xgb_overall["roc_auc"],
                "brier": xgb_overall["brier"],
                "log_loss": xgb_overall["log_loss"],
                "ece": ece,
                "acc_minus_always_up": xgb_overall["acc_minus_always_up"],
            },
            extra={"best_params": best_params, "seeds": list(ENSEMBLE_SEEDS)},
            base_dir=models_dir,
        )

    if report_path is not None:
        _write_eval_report(
            report_path=report_path,
            tune_df=tune_df,
            best_params=best_params,
            per_year_df=pd.DataFrame(per_year_metrics),
            overall_models=overall_models,
            rel_df=rel_df,
            ece=ece,
            shap_top10=shap_top10,
            verdict=verdict,
        )

    return {
        "best_params": best_params,
        "folds": folds,
        "oos_df": oos_df,
        "per_year": pd.DataFrame(per_year_metrics),
        "overall": overall_models,
        "reliability": rel_df,
        "ece": ece,
        "shap_top10": shap_top10,
        "verdict": verdict,
        "model_path": saved_path,
    }


def _write_eval_report(
    *,
    report_path: Path,
    tune_df: pd.DataFrame,
    best_params: dict[str, Any],
    per_year_df: pd.DataFrame,
    overall_models: dict[str, dict[str, Any]],
    rel_df: pd.DataFrame,
    ece: float,
    shap_top10: pd.DataFrame,
    verdict: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# NIFTY 50 Next-Day Direction Evaluation (Step 2.4-S9)",
        "",
        f"**Verdict:** {verdict}",
        "",
        f"Tuning frozen on data `<= {settings.SIGNAL_TUNE_END}`; selected params: `{best_params}`.",
        "",
        "## Overall OOS Comparison",
        "",
        "| Model | N | Accuracy | Bal Acc | ROC-AUC | Brier | Log-Loss | Acc - AlwaysUp (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, m in overall_models.items():
        lines.append(
            f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['brier']:.4f} | {m['log_loss']:.4f} | "
            f"{m['acc_minus_always_up']:+.4f} [{m['ci_low']:+.4f}, {m['ci_high']:+.4f}] |"
        )

    lines.extend(
        [
            "",
            "## Per-Year Breakdown (Calibrated XGBoost vs Baselines)",
            "",
            "| Year | N | AlwaysUp | XGB Acc | Bal Acc | ROC-AUC | Brier | Log-Loss | Edge vs Up (95% CI) | LogReg Acc | PrevDay Acc |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for _, r in per_year_df.iterrows():
        lines.append(
            f"| {int(r['year'])} | {int(r['n'])} | {r['always_up_acc']:.4f} | {r['xgb_acc']:.4f} | "
            f"{r['xgb_bal_acc']:.4f} | {r['xgb_auc']:.4f} | {r['xgb_brier']:.4f} | {r['xgb_logloss']:.4f} | "
            f"{r['xgb_edge']:+.4f} [{r['xgb_ci_low']:+.4f}, {r['xgb_ci_high']:+.4f}] | "
            f"{r['logreg_acc']:.4f} | {r['prev_day_acc']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## Sigmoid Calibration Reliability Table (ECE = {ece:.4f})",
            "",
            "| Bin | Count | Mean Conf | Empirical Acc | Abs Gap |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in rel_df.iterrows():
        if int(r["count"]) == 0:
            continue
        lines.append(
            f"| [{r['bin_lower']:.1f}, {r['bin_upper']:.1f}] | {int(r['count'])} | "
            f"{r['mean_confidence']:.4f} | {r['accuracy']:.4f} | {r['abs_gap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Global SHAP Top-10 Features",
            "",
            "| Rank | Feature | Mean |SHAP| |",
            "|---:|---|---:|",
        ]
    )
    for idx, r in shap_top10.iterrows():
        lines.append(f"| {idx + 1} | `{r['feature']}` | {r['mean_abs_shap']:.5f} |")

    if not tune_df.empty:
        lines.extend(
            [
                "",
                f"## Tuning Grid (`<= {settings.SIGNAL_TUNE_END}`)",
                "",
                "| Config | Log-Loss | ROC-AUC | Accuracy | max_depth | min_child_weight | reg_lambda |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in tune_df.iterrows():
            lines.append(
                f"| {int(r['config_id'])} | {r['log_loss']:.4f} | {r['roc_auc']:.4f} | "
                f"{r['accuracy']:.4f} | {int(r['max_depth'])} | {int(r['min_child_weight'])} | {r['reg_lambda']:.1f} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote NIFTY evaluation report to %s", report_path)


def _load_or_train_nifty_model(
    dataset_df: pd.DataFrame,
    target_date: date,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[list[XGBClassifier], LogisticRegression | None, str]:
    versions = list_versions(NIFTY_MODEL_NAME, base_dir=models_dir)
    if versions:
        loaded = load_latest(NIFTY_MODEL_NAME, base_dir=models_dir)
        meta = loaded["metadata"]
        saved_at = datetime.fromisoformat(meta["saved_at_utc"])
        if saved_at.tzinfo is None:
            saved_at = saved_at.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - saved_at).total_seconds() / 86400.0
        if age_days <= float(settings.SIGNAL_RETRAIN_MAX_AGE_DAYS):
            artifact = loaded["artifact"]
            return artifact["clfs"], artifact.get("calibrator"), str(meta["version"])

    # Retrain strictly on data < target_date (with >=1 trading day embargo)
    train_slice = dataset_df.loc[pd.Index(dataset_df.index).map(_to_date) < target_date].copy()
    if len(train_slice) < 30:
        raise ValueError(f"Insufficient training rows ({len(train_slice)}) strictly before {target_date}")

    best_params, _ = select_best_config_on_tune_window(train_slice, NIFTY_FEATURE_COLUMNS, gap=1)
    clfs = fit_xgb_ensemble(train_slice, NIFTY_FEATURE_COLUMNS, params=best_params, seeds=ENSEMBLE_SEEDS)

    calibrator = None
    folds = yearly_expanding_splits(train_slice.index, years=sorted({_to_date(d).year for d in train_slice.index})[1:], gap=1)
    if folds:
        last_yr, tr_d, te_d = folds[-1]
        cal_clfs = fit_xgb_ensemble(train_slice.loc[tr_d], NIFTY_FEATURE_COLUMNS, params=best_params, seeds=ENSEMBLE_SEEDS)
        raw_p, _ = predict_xgb_ensemble(cal_clfs, train_slice.loc[te_d], NIFTY_FEATURE_COLUMNS)
        calibrator = fit_sigmoid_calibrator(raw_p, train_slice.loc[te_d, "y_up"].to_numpy())

    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    save_model(
        NIFTY_MODEL_NAME,
        version,
        {"clfs": clfs, "calibrator": calibrator},
        feature_cols=NIFTY_FEATURE_COLUMNS,
        train_date_range=(str(train_slice.index.min()), str(train_slice.index.max())),
        seed=settings.RANDOM_SEED,
        extra={"best_params": best_params},
        base_dir=models_dir,
    )
    return clfs, calibrator, version


def predict_nifty_for_ds(
    ds: str,
    *,
    store: Any | None = None,
    index_df: pd.DataFrame | None = None,
    panel: pd.DataFrame | None = None,
    flows_df: pd.DataFrame | None = None,
    macro_df: pd.DataFrame | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """
    Predict next-day NIFTY direction for trading day `ds` (= T, made at 08:30 IST).
    Refuses if T-1 NIFTY market data is missing, retrains only when the saved
    model is missing or older than SIGNAL_RETRAIN_MAX_AGE_DAYS, and upserts to
    `nifty_predictions`.
    """
    target_date = datetime.strptime(ds.strip(), "%Y-%m-%d").date()

    own_store = store is None
    active_store = store if store is not None else DataStore()
    try:
        idx_df = index_df.copy() if index_df is not None else load_index()
        panel_df = panel if panel is not None else load_panel(store=active_store)
        flows = flows_df if flows_df is not None else active_store.get_fii_dii()
        macro = macro_df if macro_df is not None else active_store.get_macro()

        idx_work = idx_df.copy()
        idx_work["trade_date"] = pd.to_datetime(idx_work["trade_date"]).dt.date
        prior_dates = sorted(d for d in idx_work["trade_date"].dropna().unique() if d < target_date)
        if not prior_dates:
            raise ValueError(f"Missing T-1 NIFTY data for ds={ds}: no trading day before {ds}")
        latest_prior = prior_dates[-1]
        if (target_date - latest_prior).days > 5:
            raise ValueError(
                f"Missing T-1 NIFTY data for ds={ds}: latest prior trading day is {latest_prior}"
            )

        if target_date not in set(idx_work["trade_date"]):
            idx_work = pd.concat(
                [idx_work, pd.DataFrame([{"trade_date": target_date, "close": np.nan}])],
                ignore_index=True,
            )

        feat_df = build_nifty_features(idx_work, panel_df, flows, macro)
        if target_date not in feat_df.index:
            raise ValueError(f"Failed to build feature row for ds={ds}")

        row_df = feat_df.loc[[target_date], NIFTY_FEATURE_COLUMNS]
        required_t_minus_1 = ["nifty_ret_1d", "nifty_rsi_14", "nifty_vol_20d", "nifty_dist_ma50"]
        missing_core = [c for c in required_t_minus_1 if pd.isna(row_df[c].iloc[0])]
        if missing_core:
            raise ValueError(f"Missing T-1 NIFTY features for ds={ds}: {missing_core}")

        dataset_df = assemble_nifty_dataset(idx_df, panel_df, flows, macro)
        clfs, calibrator, model_version = _load_or_train_nifty_model(
            dataset_df, target_date, models_dir=models_dir
        )

        raw_p, p_std_arr = predict_xgb_ensemble(clfs, row_df, NIFTY_FEATURE_COLUMNS)
        cal_p = apply_sigmoid_calibrator(calibrator, raw_p)
        prob_up = float(cal_p[0])
        prob_std = float(p_std_arr[0])
        direction = "UP" if prob_up >= 0.5 else "DOWN"
        confidence = prob_up if direction == "UP" else 1.0 - prob_up

        drivers = compute_shap_drivers_for_row(clfs, row_df, NIFTY_FEATURE_COLUMNS, top_k=3)
        row = {
            "trade_date": target_date.isoformat(),
            "prob_up": round(prob_up, 6),
            "prob_std": round(prob_std, 6),
            "direction": direction,
            "confidence": round(confidence, 6),
            "drivers": drivers,
            "narrative": None,
            "model_version": model_version,
        }
        active_store.upsert_nifty_prediction(row)
        logger.info(
            "predict_nifty(%s): direction=%s prob_up=%.4f prob_std=%.4f model=%s",
            ds,
            direction,
            prob_up,
            prob_std,
            model_version,
        )
        return row
    finally:
        if own_store and hasattr(active_store, "close"):
            active_store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.nifty.run_nifty",
        description="Run NIFTY next-day XGBoost expanding-window evaluation and save report + model.",
    )
    parser.add_argument("--shuffle-labels", action="store_true", help="Permute training labels (sanity check).")
    args = parser.parse_args(argv)

    index_df = load_index()
    with DataStore() as store:
        panel = load_panel(store=store)
        flows_df = store.get_fii_dii()
        macro_df = store.get_macro()

    dataset_df = assemble_nifty_dataset(index_df, panel, flows_df, macro_df)
    res = run_walkforward_evaluation(
        dataset_df,
        NIFTY_FEATURE_COLUMNS,
        shuffle_labels=args.shuffle_labels,
    )
    logger.info("NIFTY evaluation verdict: %s", res["verdict"])
    if res["model_path"] is not None:
        logger.info("Saved final NIFTY ensemble to %s", res["model_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
