"""
src/signals/run_baseline.py

Step 2.3-S4: Train untuned LightGBM (class_weight="balanced" vs None) on
label_end_date <= SIGNAL_TUNE_END (2021-12-31, embargoed), evaluate on 2022 only,
and compare against always-HOLD, class-prior random, and trend-rule baselines.

Writes reports/signals/baseline_val.md.
Use --random-split ONLY for the break-it leakage demonstration.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import settings
from src.signals.dataset_signal import load_signal_dataset
from src.signals.evaluate_signal import (
    CLASS_NAMES,
    baseline_always_hold_proba,
    baseline_prior_random,
    baseline_trend_rule_proba,
    evaluate_predictions,
)
from src.signals.lgbm_model import fit_lgbm, predict_proba
from src.signals.splits import embargoed_split
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_BASELINE_REPORT = settings.PROJECT_ROOT / "reports" / "signals" / "baseline_val.md"


def _format_confusion_md(title: str, cm_counts: np.ndarray, cm_norm: np.ndarray) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| True \\ Pred | SELL (0) | HOLD (1) | BUY (2) | Row Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for i, cls_name in CLASS_NAMES.items():
        c = cm_counts[i]
        r = cm_norm[i]
        lines.append(
            f"| **{cls_name}** | {int(c[0])} ({r[0] * 100:.1f}%) | "
            f"{int(c[1])} ({r[1] * 100:.1f}%) | "
            f"{int(c[2])} ({r[2] * 100:.1f}%) | {r[i] * 100:.1f}% |"
        )
    lines.append("")
    return lines


def render_baseline_markdown(
    results: list[tuple[str, dict[str, Any]]],
    *,
    train_meta: pd.DataFrame,
    val_meta: pd.DataFrame,
    random_split: bool,
) -> str:
    tr_dates = train_meta.index.get_level_values("trade_date")
    va_dates = val_meta.index.get_level_values("trade_date")

    lines: list[str] = [
        "# Step 2.3-S4: Baseline LightGBM Validation (2022)",
        "",
        f"- **Split mode**: `{'random-split (LEAKAGE DEMO)' if random_split else 'chronological embargoed'}`",
        f"- **Train rows**: {len(train_meta)} (`{tr_dates.min()}` .. `{tr_dates.max()}`, max `label_end_date` = `{train_meta['label_end_date'].max()}`)",
        f"- **Validation rows**: {len(val_meta)} (`{va_dates.min()}` .. `{va_dates.max()}`)",
        "- **Guardrail**: Asserted zero `2023+` dates entered features, labels, or splits.",
        "",
        "## Summary Metrics",
        "",
        "| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, m in results:
        pc = m["per_class"]
        s, h, b = pc["SELL"], pc["HOLD"], pc["BUY"]
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['macro_f1']:.4f} | {m['multi_logloss']:.4f} | "
            f"{s['f1']:.3f} ({s['precision']:.3f}/{s['recall']:.3f}) | "
            f"{h['f1']:.3f} ({h['precision']:.3f}/{h['recall']:.3f}) | "
            f"{b['f1']:.3f} ({b['precision']:.3f}/{b['recall']:.3f}) |"
        )

    lines.extend(
        [
            "",
            "## Mean 5-Day Forward Return by Predicted Class (Date-Averaged)",
            "",
            "| Model / Baseline | Pred SELL (n) | Pred HOLD (n) | Pred BUY (n) |",
            "|---|---:|---:|---:|",
        ]
    )

    def _fmt_ret(entry: dict[str, float | int]) -> str:
        val = entry["mean_ret"]
        n = int(entry["n_preds"])
        return f"{val * 100:+.3f}% ({n})" if pd.notna(val) else f"n/a ({n})"

    for name, m in results:
        mr = m["mean_fwd_ret_by_pred"]
        lines.append(
            f"| {name} | {_fmt_ret(mr['SELL'])} | {_fmt_ret(mr['HOLD'])} | {_fmt_ret(mr['BUY'])} |"
        )

    lines.append("")
    for name, m in results[:2]:
        lines.extend(_format_confusion_md(f"Confusion Matrix — {name}", m["confusion_counts"], m["confusion_norm"]))

    return "\n".join(lines)


def run_baseline(
    *,
    random_split: bool = False,
    output_path: Path = DEFAULT_BASELINE_REPORT,
) -> list[tuple[str, dict[str, Any]]]:
    """Load <= 2022 data, assert zero 2023+ leakage, fit models + baselines, and report."""
    X, meta = load_signal_dataset(end="2022-12-31")
    if X.empty or meta.empty:
        raise RuntimeError("Loaded empty signal dataset for <= 2022-12-31")

    cutoff_2023 = date(2023, 1, 1)
    assert (X.index.get_level_values("trade_date") < cutoff_2023).all(), "2023+ date found in X"
    assert (meta.index.get_level_values("trade_date") < cutoff_2023).all(), "2023+ date found in meta"
    assert (pd.to_datetime(meta["label_end_date"]).dt.date < cutoff_2023).all(), (
        "2023+ label_end_date found in meta"
    )

    tune_end_d = pd.Timestamp(settings.SIGNAL_TUNE_END).date()

    if not random_split:
        train_meta, val_meta = embargoed_split(
            meta,
            train_end=tune_end_d,
            test_start="2022-01-01",
            test_end="2022-12-31",
            embargo=True,
        )
        # Strictly enforce label_end_date <= SIGNAL_TUNE_END (2021-12-31).
        train_meta = train_meta.loc[
            pd.to_datetime(train_meta["label_end_date"]).dt.date <= tune_end_d
        ].copy()
        assert (pd.to_datetime(train_meta["label_end_date"]).dt.date <= tune_end_d).all()
        assert (val_meta.index.get_level_values("trade_date") >= date(2022, 1, 1)).all()
    else:
        logger.warning(
            "run_baseline: --random-split enabled! Shuffling across 2016-2022 leaks overlapping 5d labels."
        )
        val_mask_2022 = meta.index.get_level_values("trade_date") >= date(2022, 1, 1)
        val_frac = float(val_mask_2022.sum()) / float(len(meta))
        train_idx, val_idx = train_test_split(
            np.arange(len(meta)),
            test_size=val_frac,
            random_state=settings.RANDOM_SEED,
            shuffle=True,
        )
        train_meta = meta.iloc[train_idx].copy()
        val_meta = meta.iloc[val_idx].copy()

    X_train = X.loc[train_meta.index]
    y_train = train_meta["signal_class"].to_numpy(dtype=int)
    X_val = X.loc[val_meta.index]
    y_val = val_meta["signal_class"].to_numpy(dtype=int)
    val_fwd = val_meta["fwd_ret_5d"].to_numpy(dtype=float)
    val_dates = val_meta.index.get_level_values("trade_date")

    model_bal = fit_lgbm(X_train, y_train, class_weight="balanced", seed=settings.RANDOM_SEED)
    proba_bal = predict_proba(model_bal, X_val)
    eval_bal = evaluate_predictions(y_val, proba_bal, fwd_ret=val_fwd, dates=val_dates)

    model_none = fit_lgbm(X_train, y_train, class_weight=None, seed=settings.RANDOM_SEED)
    proba_none = predict_proba(model_none, X_val)
    eval_none = evaluate_predictions(y_val, proba_none, fwd_ret=val_fwd, dates=val_dates)

    proba_trend = baseline_trend_rule_proba(X_val)
    eval_trend = evaluate_predictions(y_val, proba_trend, fwd_ret=val_fwd, dates=val_dates)

    _, proba_rand = baseline_prior_random(y_train, len(y_val), seed=settings.RANDOM_SEED)
    eval_rand = evaluate_predictions(y_val, proba_rand, fwd_ret=val_fwd, dates=val_dates)

    proba_hold = baseline_always_hold_proba(len(y_val))
    eval_hold = evaluate_predictions(y_val, proba_hold, fwd_ret=val_fwd, dates=val_dates)

    results: list[tuple[str, dict[str, Any]]] = [
        ("LightGBM (balanced)", eval_bal),
        ("LightGBM (unweighted)", eval_none),
        ("Trend rule", eval_trend),
        ("Class-prior random", eval_rand),
        ("Always-HOLD", eval_hold),
    ]

    for name, m in results:
        logger.info(
            "%-22s | acc=%.4f | bal_acc=%.4f | macro_f1=%.4f | logloss=%.4f | SELL_R=%.3f HOLD_R=%.3f BUY_R=%.3f",
            name,
            m["accuracy"],
            m["balanced_accuracy"],
            m["macro_f1"],
            m["multi_logloss"],
            m["per_class"]["SELL"]["recall"],
            m["per_class"]["HOLD"]["recall"],
            m["per_class"]["BUY"]["recall"],
        )

    if not random_split:
        report_md = render_baseline_markdown(
            results,
            train_meta=train_meta,
            val_meta=val_meta,
            random_split=False,
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report_md, encoding="utf-8")
        logger.info("Wrote baseline validation report to %s", out)

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.signals.run_baseline",
        description="Run Step 2.3-S4 untuned LightGBM baseline on 2022 validation.",
    )
    parser.add_argument(
        "--random-split",
        action="store_true",
        help="Break-it mode: shuffle train/val randomly across <=2022 (does not overwrite baseline_val.md).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_baseline(random_split=args.random_split)
    return 0


if __name__ == "__main__":
    sys.exit(main())
