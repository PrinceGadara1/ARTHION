"""
src/forecasting/run_lstm.py

Step 2.2-S7: Run pooled walk-forward PriceLSTM evaluation on the 'test'
(WF_TEST_START..WF_TEST_END) or 'holdout' (HOLDOUT_START..latest) window.
Writes:
  - reports/forecasting/preds_lstm_{window}.csv
  - reports/forecasting/lstm_{window}.md

Run directly:
    python -m src.forecasting.run_lstm
    python -m src.forecasting.run_lstm --window holdout
    python -m src.forecasting.run_lstm --warm-start
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.features import align_features_and_targets, make_targets
from src.forecasting.lstm_data import LSTM_FEATURE_COLUMNS, build_lstm_features
from src.forecasting.lstm_model import lstm_fit_predict, run_overfit_check
from src.forecasting.metrics import (
    bootstrap_ci,
    directional_accuracy,
    mae,
    rmse,
    up_class_metrics,
)
from src.forecasting.walkforward import run_walk_forward, walk_forward_splits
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


def format_lstm_report(
    preds_df: pd.DataFrame,
    *,
    window: str,
    warm_start: bool,
    fold_tracker: dict[str, Any],
    total_wall_s: float,
) -> str:
    """Render Markdown evaluation report for walk-forward PriceLSTM predictions."""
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

    best_epochs = fold_tracker.get("best_epochs", [])
    mean_best_epoch = float(np.mean(best_epochs)) if best_epochs else 0.0

    lines: list[str] = [
        f"# Step 2.2-S7: Pooled PriceLSTM Report (`{window}`)",
        "",
        f"- **Rows evaluated**: {len(preds_df)} across {preds_df['symbol'].nunique()} symbols, {preds_df['fold'].nunique()} folds",
        f"- **Date range**: `{preds_df['trade_date'].min()}` to `{preds_df['trade_date'].max()}`",
        f"- **Config**: `seq_len={settings.SEQ_LEN}`, `max_epochs={settings.LSTM_MAX_EPOCHS}`, `batch_size={settings.LSTM_BATCH_SIZE}`, `num_threads={settings.LSTM_NUM_THREADS}`, `warm_start={warm_start}`",
        f"- **Runtime**: total wall time `{total_wall_s:.2f}s`, mean best epoch `{mean_best_epoch:.1f}`",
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
        "",
        "## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)",
        f"- `TN={cls['tn']}`, `FP={cls['fp']}`, `FN={cls['fn']}`, `TP={cls['tp']}`",
        "",
        "## Per-Fold Breakdown",
        "| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |",
        "|---:|---:|---|---|---:|---:|",
    ]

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


def run_lstm_pipeline(
    *,
    window: str = "test",
    output_dir: Path = DEFAULT_REPORT_DIR,
    warm_start: bool = False,
    shuffle_labels: bool = False,
    overfit_samples: int | None = None,
    max_epochs: int = settings.LSTM_MAX_EPOCHS,
    batch_size: int = settings.LSTM_BATCH_SIZE,
) -> dict[str, Any]:
    """Load data, build causal LSTM features & targets, run walk-forward PriceLSTM, save outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel()
    index_df = load_index()
    features = build_lstm_features(panel, index_df=index_df, sector_map=settings.NIFTY_50_SECTORS)
    targets = make_targets(panel)
    X, y = align_features_and_targets(features, targets)

    model_panel = X.join(y)
    model_panel["close"] = panel.loc[X.index, "close"].astype(float)

    if overfit_samples is not None:
        hist = run_overfit_check(
            model_panel,
            LSTM_FEATURE_COLUMNS,
            n_samples=int(overfit_samples),
            seq_len=settings.SEQ_LEN,
            seed=settings.RANDOM_SEED,
        )
        return {"overfit_history": hist}

    available_dates = sorted(set(model_panel.index.get_level_values("trade_date")))
    test_start, test_end = resolve_window_bounds(window, available_dates)

    planned_folds = list(
        walk_forward_splits(
            available_dates,
            test_start=test_start,
            test_end=test_end,
            retrain_every=settings.WF_RETRAIN_EVERY_DAYS,
            gap=settings.WF_GAP_DAYS,
            train_window=settings.WF_TRAIN_WINDOW_DAYS,
        )
    )
    fold_tracker: dict[str, Any] = {"total_folds": len(planned_folds)}

    logger.info(
        "Running walk-forward PriceLSTM (window=%s, range=%s..%s, folds=%d, warm_start=%s, shuffle_labels=%s)",
        window,
        test_start,
        test_end,
        len(planned_folds),
        warm_start,
        shuffle_labels,
    )

    def _fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        return lstm_fit_predict(
            train_df,
            test_df,
            cols,
            context_features=X,
            seq_len=settings.SEQ_LEN,
            max_epochs=max_epochs,
            batch_size=batch_size,
            num_threads=settings.LSTM_NUM_THREADS,
            seed=settings.RANDOM_SEED,
            shuffle_labels=shuffle_labels,
            warm_start=warm_start,
            fold_tracker=fold_tracker,
        )

    t_all = time.perf_counter()
    raw_preds = run_walk_forward(
        model_panel,
        feature_cols=LSTM_FEATURE_COLUMNS,
        fit_predict_fn=_fit_predict,
        test_start=test_start,
        test_end=test_end,
        retrain_every=settings.WF_RETRAIN_EVERY_DAYS,
        gap=settings.WF_GAP_DAYS,
        train_window=settings.WF_TRAIN_WINDOW_DAYS,
    )
    total_wall_s = time.perf_counter() - t_all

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
    csv_path = output_dir / f"preds_lstm_{window}.csv"
    aligned_eval[csv_cols].to_csv(csv_path, index=False)

    report_text = format_lstm_report(
        aligned_eval,
        window=window,
        warm_start=warm_start,
        fold_tracker=fold_tracker,
        total_wall_s=total_wall_s,
    )
    md_path = output_dir / f"lstm_{window}.md"
    md_path.write_text(report_text, encoding="utf-8")

    wf_acc = directional_accuracy(
        aligned_eval["y_up"].to_numpy(dtype=int),
        (aligned_eval["prob_up"].to_numpy(dtype=float) >= 0.5).astype(int),
    )
    logger.info(
        "PriceLSTM (%s) complete in %.2fs: walk_forward_acc=%.2f%% | always_up=%.2f%% | csv=%s | report=%s",
        window,
        total_wall_s,
        wf_acc * 100.0,
        aligned_eval["y_up"].mean() * 100.0,
        csv_path,
        md_path,
    )

    return {
        "window": window,
        "walk_forward_acc": wf_acc,
        "total_wall_s": total_wall_s,
        "csv_path": csv_path,
        "md_path": md_path,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2-S7 pooled walk-forward PriceLSTM evaluation.",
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
        "--warm-start",
        action="store_true",
        default=False,
        help="Initialize each fold from the previous fold's best weights (default: off).",
    )
    parser.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="Break 2: randomly permute labels inside each training window.",
    )
    parser.add_argument(
        "--overfit-samples",
        type=int,
        default=None,
        help="Break 1: overfit N samples without early stopping and report train acc vs val loss.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=settings.LSTM_MAX_EPOCHS,
        help=f"Max epochs per fold (default: {settings.LSTM_MAX_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=settings.LSTM_BATCH_SIZE,
        help=f"Mini-batch size (default: {settings.LSTM_BATCH_SIZE}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_lstm_pipeline(
        window=args.window,
        output_dir=args.output_dir,
        warm_start=args.warm_start,
        shuffle_labels=args.shuffle_labels,
        overfit_samples=args.overfit_samples,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
