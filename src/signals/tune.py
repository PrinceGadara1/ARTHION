"""
src/signals/tune.py

Step 2.3-S5: Optuna hyperparameter tuning on purged chronological folds
using data with label_end_date <= SIGNAL_TUNE_END only.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from config import settings
from src.signals.dataset_signal import load_signal_dataset
from src.signals.evaluate_signal import evaluate_predictions
from src.signals.lgbm_model import DEFAULT_LGBM_PARAMS, fit_lgbm, predict_proba
from src.signals.splits import purged_time_series_folds
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "reports" / "signals"


def _to_date(val: str | date | datetime | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return pd.Timestamp(val).date()


def _extract_trade_dates(df: pd.DataFrame) -> pd.Series:
    """Return a datetime.date Series aligned to `df.index`."""
    if isinstance(df.index, pd.MultiIndex) and "trade_date" in df.index.names:
        raw = pd.Series(df.index.get_level_values("trade_date"), index=df.index)
    elif df.index.name == "trade_date":
        raw = pd.Series(df.index, index=df.index)
    elif "trade_date" in df.columns:
        raw = df["trade_date"]
    else:
        raise ValueError("DataFrame must contain 'trade_date' in index or columns")
    return pd.to_datetime(raw).dt.date


def filter_to_tune_end(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    tune_end: str | date | datetime | pd.Timestamp = settings.SIGNAL_TUNE_END,
) -> tuple[pd.DataFrame, pd.DataFrame, date]:
    """
    Keep only rows with non-null targets and `label_end_date <= tune_end`
    (and `trade_date <= tune_end`), asserting zero post-`tune_end` leakage.
    """
    if len(X) != len(meta) or not X.index.equals(meta.index):
        raise ValueError("X and meta must have identical indices")
    if "label_end_date" not in meta.columns or "signal_class" not in meta.columns:
        raise ValueError("meta must contain 'label_end_date' and 'signal_class'")

    tune_end_d = _to_date(tune_end)
    trade_dates = _extract_trade_dates(meta)
    label_end_dates = pd.to_datetime(meta["label_end_date"]).dt.date

    valid_mask = (
        meta["label_end_date"].notna()
        & meta["signal_class"].notna()
        & (trade_dates <= tune_end_d)
        & (label_end_dates <= tune_end_d)
    )
    X_filtered = X.loc[valid_mask].copy()
    meta_filtered = meta.loc[valid_mask].copy()

    assert len(meta_filtered) > 0, f"No rows remain with label_end_date <= {tune_end_d}"
    filtered_label_ends = pd.to_datetime(meta_filtered["label_end_date"]).dt.date
    filtered_trade_dates = _extract_trade_dates(meta_filtered)
    assert (filtered_label_ends <= tune_end_d).all(), (
        f"Leakage guard failed: max label_end_date={filtered_label_ends.max()} > {tune_end_d}"
    )
    assert (filtered_trade_dates <= tune_end_d).all(), (
        f"Leakage guard failed: max trade_date={filtered_trade_dates.max()} > {tune_end_d}"
    )

    dropped = len(meta) - len(meta_filtered)
    if dropped > 0:
        logger.info("filter_to_tune_end: dropped %d rows after tune_end=%s", dropped, tune_end_d)

    return X_filtered, meta_filtered, tune_end_d


def suggest_lgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample LightGBM hyperparameters from the Step 2.3-S5 search space."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "min_child_samples": trial.suggest_int("min_child_samples", 100, 600),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
    }


def _build_fold_indices(
    meta: pd.DataFrame,
    *,
    n_folds: int,
    embargo: int,
    seed: int,
    random_folds: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Build positional (train_idx, val_idx) arrays and descriptive fold metadata."""
    trade_dates = _extract_trade_dates(meta)
    y = meta["signal_class"].to_numpy(dtype=int)

    fold_indices: list[tuple[np.ndarray, np.ndarray]] = []
    fold_ranges: list[dict[str, Any]] = []

    if random_folds:
        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 0 and int(counts.min()) >= n_folds:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros(len(y)), y)
        else:
            splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(np.zeros(len(y)))

        for fold_num, (train_idx, val_idx) in enumerate(split_iter, start=1):
            tr_dates = trade_dates.iloc[train_idx]
            va_dates = trade_dates.iloc[val_idx]
            fold_indices.append((train_idx, val_idx))
            fold_ranges.append(
                {
                    "fold": fold_num,
                    "train_start": str(tr_dates.min()),
                    "train_end": str(tr_dates.max()),
                    "val_start": str(va_dates.min()),
                    "val_end": str(va_dates.max()),
                    "n_train": int(len(train_idx)),
                    "n_val": int(len(val_idx)),
                }
            )
        return fold_indices, fold_ranges

    date_folds = purged_time_series_folds(trade_dates, n_folds=n_folds, embargo=embargo)
    for fold_num, (train_dates, val_dates) in enumerate(date_folds, start=1):
        train_set = set(train_dates)
        val_set = set(val_dates)
        train_idx = np.flatnonzero(trade_dates.isin(train_set).to_numpy())
        val_idx = np.flatnonzero(trade_dates.isin(val_set).to_numpy())
        fold_indices.append((train_idx, val_idx))
        fold_ranges.append(
            {
                "fold": fold_num,
                "train_start": str(train_dates[0]),
                "train_end": str(train_dates[-1]),
                "val_start": str(val_dates[0]),
                "val_end": str(val_dates[-1]),
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )
    return fold_indices, fold_ranges


def _evaluate_params_on_folds(
    X: pd.DataFrame,
    y: np.ndarray,
    fold_indices: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    *,
    seed: int,
) -> tuple[list[float], float, float]:
    """Fit LightGBM (`class_weight='balanced'`) per fold and return (fold_scores, mean, std)."""
    fold_scores: list[float] = []
    for train_idx, val_idx in fold_indices:
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]
        model = fit_lgbm(X_tr, y_tr, params=params, class_weight="balanced", seed=seed)
        proba = predict_proba(model, X_va)
        metrics = evaluate_predictions(y_va, proba)
        fold_scores.append(float(metrics["macro_f1"]))

    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
    return fold_scores, mean_score, std_score


def _build_noise_sentence(best_mean: float, best_std: float, default_mean: float) -> str:
    """Generate one sentence stating whether the tuning gain exceeds fold-to-fold noise."""
    gain = best_mean - default_mean
    if gain > best_std:
        return (
            f"The mean macro-F1 gain over S4 defaults ({gain:+.4f}) exceeds the fold-to-fold "
            f"standard deviation ({best_std:.4f}), indicating an improvement larger than cross-fold noise."
        )
    return (
        f"The mean macro-F1 gain over S4 defaults ({gain:+.4f}) does not exceed the fold-to-fold "
        f"standard deviation ({best_std:.4f}), indicating the apparent improvement is within fold-to-fold noise."
    )


def _format_tuning_markdown(
    *,
    study: optuna.Study,
    payload: dict[str, Any],
    noise_sentence: str,
) -> str:
    """Render reports/signals/tuning.md."""
    fold_mode = "random_folds (LEAKY break-it)" if payload["random_folds"] else "purged_chronological"
    lines: list[str] = [
        "# Step 2.3-S5: LightGBM Optuna Hyperparameter Tuning",
        "",
        f"- **Fold mode**: `{fold_mode}`",
        f"- **Tune end**: `{payload['tune_end']}` (asserted all `label_end_date <= {payload['tune_end']}`)",
        f"- **Rows used**: {payload['n_rows_used']} (`{payload['min_trade_date_used']}` .. `{payload['max_trade_date_used']}`, max `label_end_date` = `{payload['max_label_end_date_used']}`)",
        f"- **Trials / Folds / Embargo**: {payload['n_trials']} trials, {payload['n_folds']} folds, embargo={payload['embargo_days']}d, seed={payload['seed']}",
        "",
        "## Top-5 Trials",
        "",
        "| Rank | Trial | Mean Macro-F1 | Fold Std | num_leaves | max_depth | lr | n_estimators | min_child_samples | subsample | colsample | reg_lambda | reg_alpha |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    top5 = sorted(completed, key=lambda t: float(t.value), reverse=True)[:5]
    for rank, t in enumerate(top5, start=1):
        p = t.params
        t_std = float(t.user_attrs.get("fold_std", 0.0))
        lines.append(
            f"| {rank} | {t.number} | {float(t.value):.4f} | {t_std:.4f} | "
            f"{p['num_leaves']} | {p['max_depth']} | {p['learning_rate']:.4f} | "
            f"{p['n_estimators']} | {p['min_child_samples']} | {p['subsample']:.3f} | "
            f"{p['colsample_bytree']:.3f} | {p['reg_lambda']:.3f} | {p['reg_alpha']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Fold-Wise Scores: Best Tuned vs S4 Default Params (Same Folds)",
            "",
            "| Fold | Train Range (n) | Val Range (n) | S4 Default Macro-F1 | Best Tuned Macro-F1 | Diff (Best - Default) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )

    best_scores = payload["fold_scores"]
    def_scores = payload["default_fold_scores"]
    for idx, fr in enumerate(payload["fold_ranges"]):
        b_val = best_scores[idx]
        d_val = def_scores[idx]
        lines.append(
            f"| Fold {fr['fold']} | `{fr['train_start']}..{fr['train_end']}` ({fr['n_train']}) | "
            f"`{fr['val_start']}..{fr['val_end']}` ({fr['n_val']}) | "
            f"{d_val:.4f} | {b_val:.4f} | {b_val - d_val:+.4f} |"
        )

    b_mean = payload["best_mean_macro_f1"]
    b_std = payload["best_std_macro_f1"]
    d_mean = payload["default_mean_macro_f1"]
    d_std = payload["default_std_macro_f1"]
    lines.append(
        f"| **Mean** | — | — | **{d_mean:.4f}** | **{b_mean:.4f}** | **{b_mean - d_mean:+.4f}** |"
    )
    lines.append(
        f"| **Fold Std** | — | — | {d_std:.4f} | {b_std:.4f} | — |"
    )
    lines.extend(["", "## Fold Noise Assessment", "", noise_sentence, ""])
    return "\n".join(lines)


def run_tuning(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    n_trials: int = settings.OPTUNA_N_TRIALS,
    n_folds: int = settings.OPTUNA_N_FOLDS,
    embargo: int = settings.SIGNAL_GAP_DAYS,
    seed: int = settings.RANDOM_SEED,
    tune_end: str | date | datetime | pd.Timestamp = settings.SIGNAL_TUNE_END,
    random_folds: bool = False,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """
    Tune LightGBM hyperparameters with Optuna TPE on `(X, meta)` restricted to
    `label_end_date <= tune_end`, compare against S4 defaults on identical folds,
    and write `best_params.json` and `tuning.md`.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    X_tune, meta_tune, tune_end_d = filter_to_tune_end(X, meta, tune_end=tune_end)
    y_tune = meta_tune["signal_class"].to_numpy(dtype=int)
    trade_dates = _extract_trade_dates(meta_tune)
    label_end_dates = pd.to_datetime(meta_tune["label_end_date"]).dt.date

    fold_indices, fold_ranges = _build_fold_indices(
        meta_tune,
        n_folds=n_folds,
        embargo=embargo,
        seed=seed,
        random_folds=random_folds,
    )

    logger.info(
        "run_tuning: rows=%d n_trials=%d n_folds=%d embargo=%d random_folds=%s tune_end=%s",
        len(X_tune),
        n_trials,
        len(fold_indices),
        embargo,
        random_folds,
        tune_end_d,
    )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_lgbm_params(trial)
        fold_scores, mean_score, std_score = _evaluate_params_on_folds(
            X_tune, y_tune, fold_indices, params, seed=seed
        )
        trial.set_user_attr("fold_scores", fold_scores)
        trial.set_user_attr("fold_std", std_score)
        return mean_score

    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_fold_scores = [float(s) for s in best_trial.user_attrs["fold_scores"]]
    best_mean = float(best_trial.value)
    best_std = float(best_trial.user_attrs["fold_std"])

    default_fold_scores, default_mean, default_std = _evaluate_params_on_folds(
        X_tune, y_tune, fold_indices, DEFAULT_LGBM_PARAMS, seed=seed
    )

    noise_sentence = _build_noise_sentence(best_mean, best_std, default_mean)

    payload: dict[str, Any] = {
        "params": best_params,
        "seed": int(seed),
        "n_trials": int(n_trials),
        "n_folds": int(len(fold_indices)),
        "embargo_days": int(embargo),
        "random_folds": bool(random_folds),
        "tune_end": str(tune_end_d),
        "min_trade_date_used": str(trade_dates.min()),
        "max_trade_date_used": str(trade_dates.max()),
        "max_label_end_date_used": str(label_end_dates.max()),
        "n_rows_used": int(len(X_tune)),
        "metric": "macro_f1",
        "fold_scores": best_fold_scores,
        "best_mean_macro_f1": best_mean,
        "best_std_macro_f1": best_std,
        "default_fold_scores": default_fold_scores,
        "default_mean_macro_f1": default_mean,
        "default_std_macro_f1": default_std,
        "fold_ranges": fold_ranges,
        "noise_assessment": noise_sentence,
        "date": datetime.now(timezone.utc).isoformat(),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "best_params.json"
    md_path = out_dir / "tuning.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_text = _format_tuning_markdown(study=study, payload=payload, noise_sentence=noise_sentence)
    md_path.write_text(md_text, encoding="utf-8")

    logger.info(
        "run_tuning complete: best_mean=%.4f (std=%.4f) vs default=%.4f | saved %s and %s",
        best_mean,
        best_std,
        default_mean,
        json_path,
        md_path,
    )
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.3-S5: Optuna LightGBM tuning on purged chronological folds."
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=settings.OPTUNA_N_TRIALS,
        help=f"Number of Optuna trials (default: {settings.OPTUNA_N_TRIALS})",
    )
    parser.add_argument(
        "--random-folds",
        action="store_true",
        help="Break-it mode: use shuffled K-fold instead of purged chronological folds.",
    )
    parser.add_argument(
        "--tune-end",
        type=str,
        default=settings.SIGNAL_TUNE_END,
        help=f"Latest allowed label_end_date (default: {settings.SIGNAL_TUNE_END})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for best_params.json and tuning.md (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    X, meta = load_signal_dataset(end=args.tune_end)
    return run_tuning(
        X,
        meta,
        n_trials=args.trials,
        n_folds=settings.OPTUNA_N_FOLDS,
        embargo=settings.SIGNAL_GAP_DAYS,
        seed=settings.RANDOM_SEED,
        tune_end=args.tune_end,
        random_folds=args.random_folds,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    result = main()
    print(
        f"Best mean macro-F1: {result['best_mean_macro_f1']:.4f} "
        f"(std={result['best_std_macro_f1']:.4f}) vs S4 default: {result['default_mean_macro_f1']:.4f}"
    )
    print(result["noise_assessment"])
