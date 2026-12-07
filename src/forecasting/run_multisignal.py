"""
src/forecasting/run_multisignal.py

Step 2.2-S8: Paired walk-forward comparison of XGBoost A (price-only) vs
XGBoost B (price + daily sentiment) over the daily_sentiment era
(first daily_sentiment date .. latest), using identical splits, seeds, and
XGBoost hyperparameters.

Writes:
  - reports/forecasting/sentiment_coverage.md
  - reports/forecasting/preds_xgb_sent_era.csv
  - reports/forecasting/xgb_sent_era.md

Run directly:
    python -m src.forecasting.run_multisignal
    python -m src.forecasting.run_multisignal --retrain-every 60
    python -m src.forecasting.run_multisignal --leak-tomorrow
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.features import (
    FEATURE_COLUMNS,
    align_features_and_targets,
    build_features,
    make_targets,
)
from src.forecasting.metrics import bootstrap_ci, directional_accuracy
from src.forecasting.sentiment_features import (
    MIN_ERA_TRADING_DAYS,
    SENTIMENT_FEATURE_COLUMNS,
    build_sentiment_features,
    load_daily_sentiment,
    write_sentiment_coverage_report,
)
from src.forecasting.walkforward import run_walk_forward
from src.forecasting.xgb_model import xgb_fit_predict
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REPORT_DIR = settings.PROJECT_ROOT / "reports" / "forecasting"


def _attach_close_column(panel: pd.DataFrame, target_index: pd.MultiIndex) -> pd.Series:
    """Lookup close prices aligned to target_index (symbol, trade_date)."""
    if isinstance(panel.index, pd.MultiIndex) and {"symbol", "trade_date"}.issubset(
        set(panel.index.names)
    ):
        close_s = panel["close"]
    else:
        tmp = panel.copy()
        tmp["symbol"] = tmp["symbol"].astype(str).str.strip().str.upper()
        tmp["trade_date"] = pd.to_datetime(tmp["trade_date"]).dt.date
        close_s = tmp.set_index(["symbol", "trade_date"])["close"]
    return close_s.loc[target_index].astype(float)


def format_multisignal_report(
    eval_df: pd.DataFrame,
    *,
    era_start: date,
    era_end: date,
    era_trading_days: int,
    retrain_every: int,
    leak_tomorrow: bool,
) -> tuple[str, dict[str, Any]]:
    """Render Markdown comparison report for Model A (price) vs Model B (price+sentiment)."""
    dates = eval_df["trade_date"].to_numpy()
    y_up = eval_df["y_up"].to_numpy(dtype=int)
    pred_a = (eval_df["prob_up_a"].to_numpy(dtype=float) >= 0.5).astype(int)
    pred_b = (eval_df["prob_up_b"].to_numpy(dtype=float) >= 0.5).astype(int)

    correct_a = (y_up == pred_a).astype(float)
    correct_b = (y_up == pred_b).astype(float)
    diff_ab = correct_a - correct_b

    acc_a, ci_a_lo, ci_a_hi = bootstrap_ci(
        dates, correct_a, n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
    )
    acc_b, ci_b_lo, ci_b_hi = bootstrap_ci(
        dates, correct_b, n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
    )
    diff_mean, diff_lo, diff_hi = bootstrap_ci(
        dates, diff_ab, n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
    )

    news_mask = eval_df["has_news"].to_numpy(dtype=int) == 1
    n_news = int(news_mask.sum())
    if n_news > 0:
        dates_news = dates[news_mask]
        acc_a_news, _, _ = bootstrap_ci(
            dates_news, correct_a[news_mask], n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
        )
        acc_b_news, _, _ = bootstrap_ci(
            dates_news, correct_b[news_mask], n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
        )
        diff_news_mean, diff_news_lo, diff_news_hi = bootstrap_ci(
            dates_news, diff_ab[news_mask], n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
        )
    else:
        acc_a_news = float("nan")
        acc_b_news = float("nan")
        diff_news_mean = float("nan")
        diff_news_lo = float("nan")
        diff_news_hi = float("nan")

    lines: list[str] = [
        "# Step 2.2-S8: Multi-Signal XGBoost Comparison (Price-Only A vs Price+Sentiment B)",
        "",
    ]
    if era_trading_days < MIN_ERA_TRADING_DAYS:
        warn_msg = (
            f"Sentiment era spans only {era_trading_days} trading days (< {MIN_ERA_TRADING_DAYS}); "
            "statistical power is low and confidence intervals should be interpreted cautiously."
        )
        logger.warning("MULTISIGNAL WARNING: %s", warn_msg)
        lines.extend([f"> **WARNING**: {warn_msg}", ""])

    if leak_tomorrow:
        lines.extend(
            [
                "> **LEAKAGE MODE ACTIVE (`--leak-tomorrow`)**: sentiment shifted -1 trading day for Break 1.",
                "",
            ]
        )

    lines.extend(
        [
            f"- **Sentiment era**: `{era_start}` to `{era_end}` ({era_trading_days} trading days)",
            f"- **Walk-forward config**: `retrain_every={retrain_every}`, `gap={settings.WF_GAP_DAYS}`, `train_window={settings.WF_TRAIN_WINDOW_DAYS}`",
            f"- **Rows evaluated**: {len(eval_df)} across {eval_df['symbol'].nunique()} symbols, {eval_df['fold'].nunique()} folds",
            f"- **Rows with news (`has_news == 1`)**: {n_news} ({(100.0 * n_news / len(eval_df)) if len(eval_df) else 0.0:.2f}%)",
            "",
            "## All Era Rows Comparison",
            "| Metric | Value (95% Date-Bootstrap CI) |",
            "|---|---|",
            f"| Model A (Price-Only) Accuracy | **{acc_a:.2%}** [{ci_a_lo:.2%}, {ci_a_hi:.2%}] |",
            f"| Model B (Price+Sentiment) Accuracy | **{acc_b:.2%}** [{ci_b_lo:.2%}, {ci_b_hi:.2%}] |",
            f"| Paired Difference (A - B) | **{diff_mean:+.2%}** [{diff_lo:+.2%}, {diff_hi:+.2%}] |",
            "",
            f"## `has_news == 1` Subset Only (`n={n_news}`)",
            "| Metric | Value |",
            "|---|---|",
        ]
    )

    if n_news > 0:
        lines.extend(
            [
                f"| Model A (Price-Only) Accuracy (`n={n_news}`) | **{acc_a_news:.2%}** |",
                f"| Model B (Price+Sentiment) Accuracy (`n={n_news}`) | **{acc_b_news:.2%}** |",
                f"| Paired Difference (A - B, `has_news == 1`) | **{diff_news_mean:+.2%}** [{diff_news_lo:+.2%}, {diff_news_hi:+.2%}] |",
            ]
        )
    else:
        lines.append("| No `has_news == 1` rows in evaluation window | n/a |")

    lines.extend(
        [
            "",
            "## Per-Fold Breakdown",
            "| Fold | Rows | News Rows | Start Date | End Date | Acc A | Acc B | A - B |",
            "|---:|---:|---:|---|---|---:|---:|---:|",
        ]
    )

    for fold_id, grp in eval_df.groupby("fold", sort=True):
        fy = grp["y_up"].to_numpy(dtype=int)
        fa = (grp["prob_up_a"].to_numpy(dtype=float) >= 0.5).astype(int)
        fb = (grp["prob_up_b"].to_numpy(dtype=float) >= 0.5).astype(int)
        acc_fa = directional_accuracy(fy, fa)
        acc_fb = directional_accuracy(fy, fb)
        f_news = int((grp["has_news"].to_numpy(dtype=int) == 1).sum())
        lines.append(
            f"| {int(fold_id)} | {len(grp)} | {f_news} | {grp['trade_date'].min()} | "
            f"{grp['trade_date'].max()} | {acc_fa:.2%} | {acc_fb:.2%} | {acc_fa - acc_fb:+.2%} |"
        )

    stats = {
        "acc_a": acc_a,
        "acc_b": acc_b,
        "diff_ab": diff_mean,
        "diff_ci": (diff_lo, diff_hi),
        "n_news": n_news,
        "acc_a_news": acc_a_news,
        "acc_b_news": acc_b_news,
        "diff_ab_news": diff_news_mean,
        "diff_news_ci": (diff_news_lo, diff_news_hi),
        "n_folds": int(eval_df["fold"].nunique()),
    }
    return "\n".join(lines) + "\n", stats


def run_multisignal_from_frames(
    panel: pd.DataFrame,
    index_df: pd.DataFrame | None,
    sentiment_df: pd.DataFrame | None,
    *,
    retrain_every: int = 20,
    train_window: int = settings.WF_TRAIN_WINDOW_DAYS,
    gap: int = settings.WF_GAP_DAYS,
    output_dir: Path = DEFAULT_REPORT_DIR,
    leak_tomorrow: bool = False,
) -> dict[str, Any]:
    """Run coverage check + paired walk-forward XGBoost A vs B from in-memory frames."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = build_features(panel, index_df=index_df, sector_map=settings.NIFTY_50_SECTORS)
    targets = make_targets(panel)
    X_price, y = align_features_and_targets(features, targets)

    cov_path, cov_summary = write_sentiment_coverage_report(
        X_price.index,
        sentiment_df,
        output_path=output_dir / "sentiment_coverage.md",
    )

    if sentiment_df is None or sentiment_df.empty:
        raise ValueError(
            f"daily_sentiment is empty (wrote {cov_path}); run Step 2.1-S5 aggregation before multisignal."
        )

    era_start: date = cov_summary["first_date"]
    all_dates = sorted(set(X_price.index.get_level_values("trade_date")))
    era_end: date = max(all_dates)
    era_trading_days = len([d for d in all_dates if era_start <= d <= era_end])

    sent_feats = build_sentiment_features(
        X_price.index,
        sentiment_df,
        leak_shift_days=-1 if leak_tomorrow else 0,
    )

    model_panel = X_price.join(sent_feats).join(y)
    model_panel["close"] = _attach_close_column(panel, X_price.index)

    price_cols = list(FEATURE_COLUMNS)
    multisignal_cols = list(FEATURE_COLUMNS) + list(SENTIMENT_FEATURE_COLUMNS)

    logger.info(
        "Running multisignal walk-forward (era=%s..%s, trading_days=%d, retrain_every=%d, leak_tomorrow=%s)",
        era_start,
        era_end,
        era_trading_days,
        retrain_every,
        leak_tomorrow,
    )

    preds_a = run_walk_forward(
        model_panel,
        feature_cols=price_cols,
        fit_predict_fn=lambda tr, te, cols: xgb_fit_predict(
            tr, te, cols, seed=settings.RANDOM_SEED
        ),
        test_start=era_start.isoformat(),
        test_end=era_end.isoformat(),
        retrain_every=retrain_every,
        gap=gap,
        train_window=train_window,
    )

    preds_b = run_walk_forward(
        model_panel,
        feature_cols=multisignal_cols,
        fit_predict_fn=lambda tr, te, cols: xgb_fit_predict(
            tr, te, cols, seed=settings.RANDOM_SEED
        ),
        test_start=era_start.isoformat(),
        test_end=era_end.isoformat(),
        retrain_every=retrain_every,
        gap=gap,
        train_window=train_window,
    )

    joined = pd.DataFrame(
        {
            "prob_up_a": preds_a["prob_up"].astype(float),
            "pred_ret_a": preds_a["pred_ret"].astype(float),
            "prob_up_b": preds_b["prob_up"].astype(float),
            "pred_ret_b": preds_b["pred_ret"].astype(float),
            "fold": preds_a["fold_id"].astype(int),
        },
        index=preds_a.index,
    ).join(
        model_panel[["target_up", "target_ret_next", "has_news", "finbert_score", "n_articles", "sent_3d_mean"]],
        how="inner",
    )

    eval_df = joined.reset_index().rename(
        columns={"target_up": "y_up", "target_ret_next": "y_ret"}
    )
    eval_df["y_up"] = eval_df["y_up"].astype(int)
    eval_df["has_news"] = eval_df["has_news"].astype(int)

    csv_cols = [
        "symbol",
        "trade_date",
        "prob_up_a",
        "pred_ret_a",
        "prob_up_b",
        "pred_ret_b",
        "y_up",
        "y_ret",
        "has_news",
        "finbert_score",
        "n_articles",
        "sent_3d_mean",
        "fold",
    ]
    csv_path = output_dir / "preds_xgb_sent_era.csv"
    eval_df[csv_cols].to_csv(csv_path, index=False)

    report_text, stats = format_multisignal_report(
        eval_df,
        era_start=era_start,
        era_end=era_end,
        era_trading_days=era_trading_days,
        retrain_every=retrain_every,
        leak_tomorrow=leak_tomorrow,
    )
    md_path = output_dir / "xgb_sent_era.md"
    md_path.write_text(report_text, encoding="utf-8")

    logger.info(
        "Multisignal complete | A=%.2f%% | B=%.2f%% | A-B=%+.2f%% [%+.2f%%, %+.2f%%] | has_news(n=%d): A=%.2f%%, B=%.2f%% | csv=%s | report=%s",
        stats["acc_a"] * 100.0,
        stats["acc_b"] * 100.0,
        stats["diff_ab"] * 100.0,
        stats["diff_ci"][0] * 100.0,
        stats["diff_ci"][1] * 100.0,
        stats["n_news"],
        stats["acc_a_news"] * 100.0 if not np.isnan(stats["acc_a_news"]) else float("nan"),
        stats["acc_b_news"] * 100.0 if not np.isnan(stats["acc_b_news"]) else float("nan"),
        csv_path,
        md_path,
    )

    return {
        "coverage_path": cov_path,
        "csv_path": csv_path,
        "md_path": md_path,
        "era_trading_days": era_trading_days,
        **stats,
    }


def run_multisignal_pipeline(
    *,
    retrain_every: int = 20,
    output_dir: Path = DEFAULT_REPORT_DIR,
    leak_tomorrow: bool = False,
) -> dict[str, Any]:
    """Load TimescaleDB OHLCV, NIFTY index, and daily_sentiment, then evaluate A vs B."""
    panel = load_panel()
    index_df = load_index()
    sentiment_df = load_daily_sentiment()
    return run_multisignal_from_frames(
        panel,
        index_df,
        sentiment_df,
        retrain_every=retrain_every,
        output_dir=output_dir,
        leak_tomorrow=leak_tomorrow,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2-S8 walk-forward XGBoost A (price) vs B (price+sentiment).",
    )
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=20,
        help="Trading days per walk-forward fold over the sentiment era (default: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Output directory (default: {DEFAULT_REPORT_DIR}).",
    )
    parser.add_argument(
        "--leak-tomorrow",
        action="store_true",
        default=False,
        help="Break 1: shift daily sentiment -1 trading day (uses tomorrow's sentiment).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_multisignal_pipeline(
        retrain_every=args.retrain_every,
        output_dir=args.output_dir,
        leak_tomorrow=args.leak_tomorrow,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
