"""
src/forecasting/run_xgb.py

Step 2.2-S5: Run pooled walk-forward XGBoost evaluation on the 'test'
(WF_TEST_START..WF_TEST_END) or 'holdout' (HOLDOUT_START..latest) window.
Writes:
  - reports/forecasting/preds_xgb_{window}.csv
  - reports/forecasting/xgb_{window}.md
  - reports/forecasting/xgb_importance_{window}.png

Run directly:
    python -m src.forecasting.run_xgb
    python -m src.forecasting.run_xgb --window holdout
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from config import settings
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.features import (
    FEATURE_COLUMNS,
    align_features_and_targets,
    build_features,
    make_targets,
)
from src.forecasting.metrics import (
    bootstrap_ci,
    directional_accuracy,
    mae,
    rmse,
    up_class_metrics,
)
from src.forecasting.walkforward import run_walk_forward
from src.forecasting.xgb_model import fit_xgb_pair, xgb_fit_predict
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REPORT_DIR = settings.PROJECT_ROOT / "reports" / "forecasting"


def resolve_window_bounds(
    window: str,
    available_dates: list[date],
) -> tuple[str, str]:
    """Return (test_start, test_end) ISO date strings for 'test' or 'holdout'."""
    if window == "test":
        return settings.WF_TEST_START, settings.WF_TEST_END
    if window == "holdout":
        if not available_dates:
            raise ValueError("No dates available to resolve holdout end date")
        return settings.HOLDOUT_START, max(available_dates).isoformat()
    raise ValueError(f"Unsupported window: {window!r}")


def plot_top_gain_importance(
    importance_records: list[dict[str, float]],
    output_path: Path,
    *,
    top_n: int = 10,
    window: str = "test",
) -> Path:
    """Plot horizontal bar chart of mean fold-wise gain importance (top N features)."""
    imp_df = pd.DataFrame(importance_records)
    mean_imp = imp_df.mean(axis=0).sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(mean_imp.index, mean_imp.values, color="#1f77b4")
    ax.set_xlabel("Mean Gain Importance across Walk-Forward Folds")
    ax.set_title(f"XGBoost Top-{len(mean_imp)} Gain Importance ({window})")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_random_kfold_accuracy(
    model_panel: pd.DataFrame,
    feature_cols: list[str],
    *,
    n_splits: int = 5,
    seed: int = settings.RANDOM_SEED,
) -> float:
    """
    Break 2 helper: run shuffled KFold cross-validation across rows to show
    how random splitting inflates directional accuracy via temporal leakage.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for train_idx, test_idx in kf.split(model_panel):
        train_df = model_panel.iloc[train_idx]
        test_df = model_panel.iloc[test_idx]
        clf, _ = fit_xgb_pair(train_df, feature_cols, seed=seed)
        probs = clf.predict_proba(test_df[feature_cols])[:, 1]
        all_true.append(test_df["target_up"].to_numpy(dtype=int))
        all_pred.append((probs >= 0.5).astype(int))

    return directional_accuracy(np.concatenate(all_true), np.concatenate(all_pred))


def format_xgb_report(
    preds_df: pd.DataFrame,
    *,
    window: str,
    importance_png: Path,
    mean_importance: pd.Series,
    kfold_acc: float | None = None,
) -> str:
    """Render Markdown evaluation report for walk-forward XGBoost predictions."""
    y_up = preds_df["y_up"].to_numpy(dtype=int)
    pred_up = (preds_df["prob_up"].to_numpy(dtype=float) >= 0.5).astype(int)
    correct = (y_up == pred_up).astype(float)
    dates = preds_df["trade_date"].to_numpy()

    acc, ci_low, ci_high = bootstrap_ci(
        dates,
        correct,
        n_boot=1000,
        seed=settings.RANDOM_SEED,
        by_date=True,
    )
    always_up_acc = float(np.mean(y_up == 1))
    cls = up_class_metrics(y_up, pred_up)

    actual_next_close = preds_df["close"].to_numpy(dtype=float) * (
        1.0 + preds_df["y_ret"].to_numpy(dtype=float)
    )
    pred_next_close = preds_df["close"].to_numpy(dtype=float) * (
        1.0 + preds_df["pred_ret"].to_numpy(dtype=float)
    )
    price_mae = mae(actual_next_close, pred_next_close)
    price_rmse = rmse(actual_next_close, pred_next_close)
    ret_mae = mae(preds_df["y_ret"].to_numpy(dtype=float), preds_df["pred_ret"].to_numpy(dtype=float))
    ret_rmse = rmse(preds_df["y_ret"].to_numpy(dtype=float), preds_df["pred_ret"].to_numpy(dtype=float))

    lines: list[str] = [
        f"# Step 2.2-S5: Pooled XGBoost Report (`{window}`)",
        "",
        f"- **Rows evaluated**: {len(preds_df)} across {preds_df['symbol'].nunique()} symbols, {preds_df['fold'].nunique()} folds",
        f"- **Date range**: `{preds_df['trade_date'].min()}` to `{preds_df['trade_date'].max()}`",
        "",
        "## Headline Metrics",
        "| Metric | Value |",
        "|---|---|",
        f"| Directional Accuracy (95% date-bootstrap CI) | **{acc:.2%}** [{ci_low:.2%}, {ci_high:.2%}] |",
        f"| Always-Up Baseline Accuracy | {always_up_acc:.2%} |",
        f"| Edge vs Always-Up | {acc - always_up_acc:+.2%} |",
        f"| Edge vs Coin Flip (50.0%) | {acc - 0.5:+.2%} |",
        f"| Up-Class Precision | {cls['precision']:.2%} |",
        f"| Up-Class Recall | {cls['recall']:.2%} |",
        f"| Next-Day Close MAE / RMSE | {price_mae:.4f} / {price_rmse:.4f} |",
        f"| Next-Day Return MAE / RMSE | {ret_mae:.6f} / {ret_rmse:.6f} |",
    ]

    if kfold_acc is not None:
        lines.append(f"| Random 5-Fold KFold Accuracy (leaky comparison) | {kfold_acc:.2%} |")

    lines.extend(
        [
            "",
            "## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)",
            f"- `TN={cls['tn']}`, `FP={cls['fp']}`, `FN={cls['fn']}`, `TP={cls['tp']}`",
            "",
            "## Top-10 Features by Mean Gain Importance",
            f"![Top-10 Gain Importance]({importance_png.name})",
            "",
            "| Rank | Feature | Mean Gain |",
            "|---:|---|---:|",
        ]
    )
    for rank, (feat, val) in enumerate(mean_importance.sort_values(ascending=False).head(10).items(), start=1):
        lines.append(f"| {rank} | `{feat}` | {val:.4f} |")

    lines.extend(
        [
            "",
            "## Per-Fold Breakdown",
            "| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |",
            "|---:|---:|---|---|---:|---:|",
        ]
    )
    for fold_id, grp in preds_df.groupby("fold", sort=True):
        f_y = grp["y_up"].to_numpy(dtype=int)
        f_p = (grp["prob_up"].to_numpy(dtype=float) >= 0.5).astype(int)
        f_acc = directional_accuracy(f_y, f_p)
        f_act_c = grp["close"].to_numpy(dtype=float) * (1.0 + grp["y_ret"].to_numpy(dtype=float))
        f_pred_c = grp["close"].to_numpy(dtype=float) * (1.0 + grp["pred_ret"].to_numpy(dtype=float))
        lines.append(
            f"| {int(fold_id)} | {len(grp)} | {grp['trade_date'].min()} | "
            f"{grp['trade_date'].max()} | {f_acc:.2%} | {mae(f_act_c, f_pred_c):.4f} |"
        )

    return "\n".join(lines) + "\n"


def run_xgb_pipeline(
    *,
    window: str = "test",
    output_dir: Path = DEFAULT_REPORT_DIR,
    shuffle_labels: bool = False,
    compare_kfold: bool = False,
) -> dict[str, Any]:
    """Load data, build causal features & targets, run walk-forward XGBoost, save outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel()
    index_df = load_index()
    features = build_features(panel, index_df=index_df, sector_map=settings.NIFTY_50_SECTORS)
    targets = make_targets(panel)
    X, y = align_features_and_targets(features, targets)

    model_panel = X.join(y)
    model_panel["close"] = panel.loc[X.index, "close"].astype(float)

    available_dates = sorted(set(model_panel.index.get_level_values("trade_date")))
    test_start, test_end = resolve_window_bounds(window, available_dates)
    logger.info(
        "Running walk-forward XGBoost (window=%s, range=%s..%s, shuffle_labels=%s)",
        window,
        test_start,
        test_end,
        shuffle_labels,
    )

    importance_records: list[dict[str, float]] = []

    def _fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return xgb_fit_predict(
            train_df,
            test_df,
            cols,
            shuffle_labels=shuffle_labels,
            seed=settings.RANDOM_SEED,
            importance_collector=importance_records,
        )

    raw_preds = run_walk_forward(
        model_panel,
        feature_cols=FEATURE_COLUMNS,
        fit_predict_fn=_fit_predict,
        test_start=test_start,
        test_end=test_end,
        retrain_every=settings.WF_RETRAIN_EVERY_DAYS,
        gap=settings.WF_GAP_DAYS,
        train_window=settings.WF_TRAIN_WINDOW_DAYS,
    )

    aligned_eval = raw_preds.join(
        model_panel[["target_up", "target_ret_next", "close"]],
        how="inner",
    ).reset_index()

    aligned_eval = aligned_eval.rename(
        columns={
            "target_up": "y_up",
            "target_ret_next": "y_ret",
            "fold_id": "fold",
        }
    )
    aligned_eval["y_up"] = aligned_eval["y_up"].astype(int)
    aligned_eval["fold"] = aligned_eval["fold"].astype(int)

    csv_cols = ["symbol", "trade_date", "prob_up", "pred_ret", "y_up", "y_ret", "fold"]
    csv_path = output_dir / f"preds_xgb_{window}.csv"
    aligned_eval[csv_cols].to_csv(csv_path, index=False)

    png_path = plot_top_gain_importance(
        importance_records,
        output_dir / f"xgb_importance_{window}.png",
        top_n=10,
        window=window,
    )

    kfold_acc: float | None = None
    if compare_kfold:
        eval_mask = (
            (pd.Series(model_panel.index.get_level_values("trade_date"), index=model_panel.index) >= date.fromisoformat(test_start))
            & (pd.Series(model_panel.index.get_level_values("trade_date"), index=model_panel.index) <= date.fromisoformat(test_end))
        )
        kfold_acc = run_random_kfold_accuracy(model_panel.loc[eval_mask], FEATURE_COLUMNS)

    mean_imp = pd.DataFrame(importance_records).mean(axis=0)
    report_text = format_xgb_report(
        aligned_eval,
        window=window,
        importance_png=png_path,
        mean_importance=mean_imp,
        kfold_acc=kfold_acc,
    )
    md_path = output_dir / f"xgb_{window}.md"
    md_path.write_text(report_text, encoding="utf-8")

    wf_acc = directional_accuracy(
        aligned_eval["y_up"].to_numpy(dtype=int),
        (aligned_eval["prob_up"].to_numpy(dtype=float) >= 0.5).astype(int),
    )
    logger.info(
        "XGBoost (%s) complete: walk_forward_acc=%.2f%% | always_up=%.2f%% | csv=%s | report=%s",
        window,
        wf_acc * 100.0,
        aligned_eval["y_up"].mean() * 100.0,
        csv_path,
        md_path,
    )
    if kfold_acc is not None:
        logger.info("Random 5-Fold KFold comparison: walk_forward=%.2f%% vs random_kfold=%.2f%%", wf_acc * 100.0, kfold_acc * 100.0)

    return {
        "window": window,
        "walk_forward_acc": wf_acc,
        "kfold_acc": kfold_acc,
        "csv_path": csv_path,
        "md_path": md_path,
        "png_path": png_path,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2-S5 pooled walk-forward XGBoost evaluation.",
    )
    parser.add_argument(
        "--window",
        choices=["test", "holdout"],
        default="test",
        help="Evaluation window: test (2022..2024) or holdout (2025..latest).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Output directory (default: {DEFAULT_REPORT_DIR})",
    )
    parser.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="Break 1: randomly permute labels inside each training window.",
    )
    parser.add_argument(
        "--compare-kfold",
        action="store_true",
        help="Break 2: also run random KFold CV and log both accuracies.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_xgb_pipeline(
        window=args.window,
        output_dir=args.output_dir,
        shuffle_labels=args.shuffle_labels,
        compare_kfold=args.compare_kfold,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
