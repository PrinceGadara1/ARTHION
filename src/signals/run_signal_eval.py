"""
src/signals/run_signal_eval.py

Step 2.3-S6: Calibrated out-of-sample evaluation on frozen tuned hyperparameters.
Trains on rows with label_end_date < start of (year - 1), calibrates with
one-vs-rest isotonic regression on (year - 1) dropping rows whose label window
crosses into `year`, and evaluates out-of-sample on `year`.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import settings
from src.forecasting.metrics import bootstrap_ci
from src.signals.calibrate import (
    apply_calibrators,
    apply_temperature,
    compute_class_priors,
    decide_signal,
    expected_calibration_error,
    fit_calibrators,
    fit_temperature,
    prior_correct,
    reliability_table,
)
from src.signals.dataset_signal import load_signal_dataset
from src.signals.evaluate_signal import (
    CLASS_NAMES,
    baseline_always_hold_proba,
    baseline_prior_random,
    baseline_trend_rule_proba,
    evaluate_predictions,
)
from src.signals.lgbm_model import fit_lgbm, predict_proba
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = _PROJECT_ROOT / "reports" / "signals" / "best_params.json"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "reports" / "signals"
ALL_EVAL_YEARS = (2023, 2024, 2025, 2026)
CONFIDENCE_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def load_frozen_params(params_path: Path | str = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """
    Load frozen hyperparameters from `best_params.json`.
    Refuses to run (raises FileNotFoundError) if the file is missing.
    """
    path = Path(params_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen hyperparameter file not found: {path}. "
            "Run `python -m src.signals.tune --trials 40` first before evaluating out-of-sample."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "params" not in payload or not isinstance(payload["params"], dict):
        raise ValueError(f"Invalid best_params.json structure in {path}: missing 'params' dict")
    return payload


def split_train_cal_test_by_year(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    year: int,
) -> tuple[
    tuple[pd.DataFrame, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame],
]:
    """
    Partition `(X, meta)` strictly chronologically for test `year`:
      - Train: `label_end_date < date(year - 1, 1, 1)`
      - Cal:   `date(year - 1, 1, 1) <= trade_date < date(year, 1, 1)` AND `label_end_date < date(year, 1, 1)`
      - Test:  `date(year, 1, 1) <= trade_date <= date(year, 12, 31)`
    """
    if len(X) != len(meta) or not X.index.equals(meta.index):
        raise ValueError("X and meta must share identical index")

    valid_mask = (
        meta["signal_class"].notna()
        & meta["label_end_date"].notna()
        & meta["fwd_ret_5d"].notna()
    )
    X_v = X.loc[valid_mask]
    meta_v = meta.loc[valid_mask]

    trade_dates = pd.Series(
        pd.to_datetime(meta_v.index.get_level_values("trade_date")).date,
        index=meta_v.index,
    )
    label_end_dates = pd.to_datetime(meta_v["label_end_date"]).dt.date

    cal_start = date(year - 1, 1, 1)
    test_start = date(year, 1, 1)
    test_end = date(year, 12, 31)

    train_mask = (trade_dates < cal_start) & (label_end_dates < cal_start)
    cal_mask = (trade_dates >= cal_start) & (trade_dates < test_start) & (label_end_dates < test_start)
    test_mask = (trade_dates >= test_start) & (trade_dates <= test_end)

    X_tr, m_tr = X_v.loc[train_mask].copy(), meta_v.loc[train_mask].copy()
    X_cal, m_cal = X_v.loc[cal_mask].copy(), meta_v.loc[cal_mask].copy()
    X_te, m_te = X_v.loc[test_mask].copy(), meta_v.loc[test_mask].copy()

    if len(m_tr) == 0:
        raise ValueError(f"Empty training split for year={year} (label_end_date < {cal_start})")
    if len(m_cal) == 0:
        raise ValueError(f"Empty calibration split for year={year} (cal_year={year - 1})")
    if len(m_te) == 0:
        raise ValueError(f"Empty test split for year={year}")

    assert (pd.to_datetime(m_tr["label_end_date"]).dt.date < cal_start).all()
    assert (pd.to_datetime(m_cal["label_end_date"]).dt.date < test_start).all()
    assert (
        pd.Series(pd.to_datetime(m_te.index.get_level_values("trade_date")).date) >= test_start
    ).all()

    return (X_tr, m_tr), (X_cal, m_cal), (X_te, m_te)


def _compute_confidence_buckets(
    y_true: np.ndarray,
    proba: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    thresholds: tuple[float, ...] = CONFIDENCE_THRESHOLDS,
    y_pred: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute count, hit rate, and date-averaged mean 5-day return for BUY and SELL buckets."""
    pred = np.argmax(proba, axis=1) if y_pred is None else np.asarray(y_pred, dtype=int)
    rows: list[dict[str, Any]] = []
    for cls in (2, 0):  # BUY then SELL
        cls_name = CLASS_NAMES[cls]
        cls_prob = proba[:, cls]
        for thr in thresholds:
            mask = (pred == cls) & (cls_prob >= thr)
            cnt = int(np.sum(mask))
            if cnt == 0:
                rows.append(
                    {
                        "signal": cls_name,
                        "threshold": thr,
                        "count": 0,
                        "hit_rate": float("nan"),
                        "mean_ret": float("nan"),
                        "n_dates": 0,
                    }
                )
                continue

            hit_rate = float(np.mean(y_true[mask] == cls))
            df_sub = pd.DataFrame({"trade_date": dates[mask], "fwd_ret": fwd_ret[mask]}).dropna(
                subset=["fwd_ret"]
            )
            if df_sub.empty:
                mean_ret = float("nan")
                n_dates = 0
            else:
                daily = df_sub.groupby("trade_date", sort=True)["fwd_ret"].mean()
                mean_ret = float(daily.mean())
                n_dates = int(len(daily))

            rows.append(
                {
                    "signal": cls_name,
                    "threshold": thr,
                    "count": cnt,
                    "hit_rate": hit_rate,
                    "mean_ret": mean_ret,
                    "n_dates": n_dates,
                }
            )
    return rows


def _compute_buy_sell_spread_ci(
    y_pred: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    *,
    seed: int = settings.RANDOM_SEED,
    n_boot: int = 1000,
) -> tuple[float, float, float, int]:
    """
    Compute per-date BUY-minus-SELL realised 5-day return spread and its 95%
    date-block bootstrap CI using `src.forecasting.metrics.bootstrap_ci`.
    """
    df = pd.DataFrame({"pred": y_pred, "fwd_ret": fwd_ret, "trade_date": dates}).dropna(
        subset=["fwd_ret"]
    )
    buy_daily = df.loc[df["pred"] == 2].groupby("trade_date", sort=True)["fwd_ret"].mean()
    sell_daily = df.loc[df["pred"] == 0].groupby("trade_date", sort=True)["fwd_ret"].mean()
    paired = pd.DataFrame({"buy": buy_daily, "sell": sell_daily}).dropna()

    if paired.empty:
        return float("nan"), float("nan"), float("nan"), 0

    spreads = (paired["buy"] - paired["sell"]).to_numpy(dtype=float)
    point, low, high = bootstrap_ci(
        paired.index.to_numpy(),
        spreads,
        n_boot=n_boot,
        ci=0.95,
        seed=seed,
        by_date=True,
    )
    return point, low, high, int(len(paired))


def _compute_rank_ic_ci(
    edge: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    *,
    seed: int = settings.RANDOM_SEED,
    n_boot: int = 1000,
) -> tuple[float, float, float, int]:
    """
    Compute per-date Spearman rank-IC between `edge` and `fwd_ret_5d`, returning
    `(mean_ic, ci_low, ci_high, n_dates)` with date-block bootstrap 95% CI.
    """
    df = pd.DataFrame({"edge": edge, "fwd_ret": fwd_ret, "trade_date": dates}).dropna(
        subset=["edge", "fwd_ret"]
    )
    ic_dates: list[Any] = []
    ic_vals: list[float] = []
    for dt, grp in df.groupby("trade_date", sort=True):
        if len(grp) < 5 or grp["edge"].nunique() < 2 or grp["fwd_ret"].nunique() < 2:
            continue
        corr = float(spearmanr(grp["edge"], grp["fwd_ret"]).statistic)
        if np.isfinite(corr):
            ic_dates.append(dt)
            ic_vals.append(corr)

    if not ic_vals:
        return float("nan"), float("nan"), float("nan"), 0

    arr = np.asarray(ic_vals, dtype=float)
    point, low, high = bootstrap_ci(
        np.asarray(ic_dates),
        arr,
        n_boot=n_boot,
        ci=0.95,
        seed=seed,
        by_date=True,
    )
    return point, low, high, int(len(ic_vals))


def _compute_quintile_spread_ci(
    edge: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    *,
    seed: int = settings.RANDOM_SEED,
    n_boot: int = 1000,
) -> tuple[float, float, float, int]:
    """
    Compute per-date top-quintile minus bottom-quintile (Q5 - Q1) forward return
    ranked by `edge`, with date-block bootstrap 95% CI.
    """
    df = pd.DataFrame({"edge": edge, "fwd_ret": fwd_ret, "trade_date": dates}).dropna(
        subset=["edge", "fwd_ret"]
    )
    q_dates: list[Any] = []
    q_spreads: list[float] = []
    for dt, grp in df.groupby("trade_date", sort=True):
        if len(grp) < 5 or grp["edge"].nunique() < 2:
            continue
        q_idx = pd.qcut(grp["edge"].rank(method="first"), 5, labels=False)
        top_ret = float(grp.loc[q_idx == 4, "fwd_ret"].mean())
        bot_ret = float(grp.loc[q_idx == 0, "fwd_ret"].mean())
        spread = top_ret - bot_ret
        if np.isfinite(spread):
            q_dates.append(dt)
            q_spreads.append(spread)

    if not q_spreads:
        return float("nan"), float("nan"), float("nan"), 0

    arr = np.asarray(q_spreads, dtype=float)
    point, low, high = bootstrap_ci(
        np.asarray(q_dates),
        arr,
        n_boot=n_boot,
        ci=0.95,
        seed=seed,
        by_date=True,
    )
    return point, low, high, int(len(q_spreads))


def _interpret_result(
    *,
    spread_point: float,
    spread_low: float,
    spread_high: float,
    cal_macro_f1: float,
    hold_macro_f1: float,
    ece_before: float,
    ece_after: float,
    calibration_method: str,
    collapse_passed: bool,
    rank_ic_point: float,
    rank_ic_low: float,
    rank_ic_high: float,
    q_spread_point: float,
    q_spread_low: float,
    q_spread_high: float,
    calibrate_on_test: bool,
) -> str:
    """Generate an interpretation paragraph in the Step 2.2 style."""
    if calibrate_on_test:
        leak_note = " [WARNING: calibrated on test set — ECE is optimistically biased and invalid for reporting.]"
    else:
        leak_note = ""

    if np.isnan(spread_point) or np.isnan(spread_low) or np.isnan(spread_high):
        ci_phrase = "BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates)."
    elif spread_low <= 0.0 <= spread_high:
        ci_phrase = (
            f"BUY-minus-SELL 5-day spread = {spread_point * 100:+.3f}% "
            f"(95% CI [{spread_low * 100:+.3f}%, {spread_high * 100:+.3f}%]); "
            "95% CI includes 0: not distinguishable from chance."
        )
    elif spread_low > 0.0:
        ci_phrase = (
            f"BUY-minus-SELL 5-day spread = {spread_point * 100:+.3f}% "
            f"(95% CI [{spread_low * 100:+.3f}%, {spread_high * 100:+.3f}%]); "
            "95% CI is strictly above 0: positive directional separation."
        )
    else:
        ci_phrase = (
            f"BUY-minus-SELL 5-day spread = {spread_point * 100:+.3f}% "
            f"(95% CI [{spread_low * 100:+.3f}%, {spread_high * 100:+.3f}%]); "
            "95% CI is strictly below 0: negative directional separation."
        )

    f1_diff = cal_macro_f1 - hold_macro_f1
    ic_phrase = (
        f"Rank-IC={rank_ic_point:+.4f} [{rank_ic_low:+.4f}, {rank_ic_high:+.4f}]"
        if not np.isnan(rank_ic_point)
        else "Rank-IC=n/a"
    )
    q_phrase = (
        f"Q5-Q1={q_spread_point * 100:+.3f}% [{q_spread_low * 100:+.3f}%, {q_spread_high * 100:+.3f}%]"
        if not np.isnan(q_spread_point)
        else "Q5-Q1=n/a"
    )
    collapse_str = "PASS" if collapse_passed else "FAIL"
    return (
        f"{ci_phrase} {ic_phrase}, {q_phrase}, collapse={collapse_str}. "
        f"LightGBM ({calibration_method}) macro-F1 ({cal_macro_f1:.4f}) vs Always-HOLD ({hold_macro_f1:.4f}) "
        f"= {f1_diff:+.4f}; chosen-class ECE {ece_before:.4f} -> {ece_after:.4f}.{leak_note}"
    )


def _fmt_pct(val: float, decimals: int = 3) -> str:
    if np.isnan(val):
        return "n/a"
    return f"{val * 100:+.{decimals}f}%"


def _fmt_rate(val: float, decimals: int = 1) -> str:
    if np.isnan(val):
        return "n/a"
    return f"{val * 100:.{decimals}f}%"


def _format_year_report(res: dict[str, Any]) -> str:
    """Render `reports/signals/signal_test_{year}.md`."""
    year = res["year"]
    cal_eval = res["cal_eval"]
    raw_eval = res["raw_eval"]
    trend_eval = res["trend_eval"]
    prior_eval = res["prior_eval"]
    hold_eval = res["hold_eval"]

    cal_method = res["calibration_method"]
    if res["calibrate_on_test"]:
        cal_desc = f"LEAKY {cal_method} calibrate-on-test (break-it)"
    elif cal_method == "prior_temp":
        cal_desc = f"prior_correct + temperature scaling (T={res['temperature']:.4f}) on {year - 1} (strictly purged)"
    else:
        cal_desc = f"one-vs-rest isotonic on {year - 1} (strictly purged)"

    shares = res["pred_shares"]
    collapse_label = "PASS" if res["collapse_passed"] else "FAIL"
    lines: list[str] = [
        f"# Step 2.3-S6: Out-of-Sample Signal Evaluation ({year})",
        "",
        f"- **Frozen params**: `reports/signals/best_params.json` (tune_end=`{res['tune_end']}`, seed={res['seed']})",
        f"- **Class weight**: `{res['class_weight']}`",
        f"- **Calibration mode**: `{cal_desc}`",
        f"- **Train priors [SELL, HOLD, BUY]**: `{[round(float(x), 4) for x in res['train_priors']]}`",
        f"- **Predicted class shares**: SELL `{shares['SELL']:.2%}`, HOLD `{shares['HOLD']:.2%}`, BUY `{shares['BUY']:.2%}`",
        f"- **Collapse check** (`min_share={res['min_pred_share']:.1%}`): **{collapse_label}**",
        f"- **Train split**: {res['n_train']} rows (`{res['train_start']}` .. `{res['train_end']}`, max `label_end_date` = `{res['train_max_label_end']}`)",
        f"- **Calibration split**: {res['n_cal']} rows (`{res['cal_start']}` .. `{res['cal_end']}`, max `label_end_date` = `{res['cal_max_label_end']}`)",
        f"- **Test split**: {res['n_test']} rows (`{res['test_start']}` .. `{res['test_end']}`)",
        "",
        "## Summary Metrics & S4 Baselines",
        "",
        "| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    model_rows = [
        ("LightGBM (calibrated)", cal_eval),
        ("LightGBM (uncalibrated)", raw_eval),
        ("Trend rule", trend_eval),
        ("Class-prior random", prior_eval),
        ("Always-HOLD", hold_eval),
    ]
    for name, m in model_rows:
        pc = m["per_class"]
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {m['macro_f1']:.4f} | {m['multi_logloss']:.4f} | "
            f"{pc['SELL']['f1']:.3f} ({pc['SELL']['precision']:.3f}/{pc['SELL']['recall']:.3f}) | "
            f"{pc['HOLD']['f1']:.3f} ({pc['HOLD']['precision']:.3f}/{pc['HOLD']['recall']:.3f}) | "
            f"{pc['BUY']['f1']:.3f} ({pc['BUY']['precision']:.3f}/{pc['BUY']['recall']:.3f}) |"
        )

    lines.extend(
        [
            "",
            "## Confusion Matrix — LightGBM (Calibrated)",
            "",
            "| True \\ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    cm = cal_eval["confusion_counts"]
    cm_norm = cal_eval["confusion_norm"]
    for idx, cls_name in enumerate(("SELL", "HOLD", "BUY")):
        sup = int(cm[idx].sum())
        rec = cm_norm[idx, idx]
        lines.append(
            f"| **{cls_name}** | {cm[idx, 0]} ({cm_norm[idx, 0] * 100:.1f}%) | "
            f"{cm[idx, 1]} ({cm_norm[idx, 1] * 100:.1f}%) | "
            f"{cm[idx, 2]} ({cm_norm[idx, 2] * 100:.1f}%) | {sup} | {rec * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Probability Calibration (Chosen-Class ECE, 10 Bins)",
            "",
            f"- **ECE before calibration (raw LightGBM)**: `{res['ece_before']:.4f}`",
            f"- **ECE after calibration ({res['calibration_method']}, chosen-class confidence)**: `{res['ece_after']:.4f}`",
            "",
            "| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in res["reliability"].iterrows():
        mc = f"{row['mean_confidence']:.4f}" if pd.notna(row["mean_confidence"]) else "n/a"
        ac = f"{row['accuracy']:.4f}" if pd.notna(row["accuracy"]) else "n/a"
        gap = f"{row['abs_gap']:.4f}" if pd.notna(row["abs_gap"]) else "n/a"
        lines.append(
            f"| [{row['bin_lower']:.1f}, {row['bin_upper']:.1f}] | {int(row['count'])} | "
            f"{row['fraction']:.3f} | {mc} | {ac} | {gap} | {row['ece_contrib']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Confidence Buckets (Calibrated Probabilities)",
            "",
            "| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for b in res["buckets"]:
        lines.append(
            f"| {b['signal']} | >= {b['threshold']:.1f} | {b['count']} | "
            f"{_fmt_rate(b['hit_rate'])} | {_fmt_pct(b['mean_ret'])} | {b['n_dates']} |"
        )

    m_ret = cal_eval["mean_fwd_ret_by_pred"]
    lines.extend(
        [
            "",
            "## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)",
            "",
            "| Predicted Signal | Mean 5d Return | Predictions | Dates |",
            "|---|---:|---:|---:|",
        ]
    )
    for cls_name in ("SELL", "HOLD", "BUY"):
        info = m_ret[cls_name]
        lines.append(
            f"| {cls_name} | {_fmt_pct(float(info['mean_ret']))} | {info['n_preds']} | {info['n_dates']} |"
        )

    sp = res["spread_point"]
    sl = res["spread_low"]
    sh = res["spread_high"]
    rsp = res["raw_spread_point"]
    rsl = res["raw_spread_low"]
    rsh = res["raw_spread_high"]
    ric_p = res["rank_ic_point"]
    ric_l = res["rank_ic_low"]
    ric_h = res["rank_ic_high"]
    qp = res["q_spread_point"]
    ql = res["q_spread_low"]
    qh = res["q_spread_high"]
    lines.extend(
        [
            "",
            f"- **BUY-minus-SELL spread, calibrated (dates={res['spread_n_dates']})**: "
            f"`{_fmt_pct(sp)}` (95% date-block bootstrap CI: `[{_fmt_pct(sl)}, {_fmt_pct(sh)}]`, 1,000 resamples)",
            f"- **BUY-minus-SELL spread, uncalibrated (dates={res['raw_spread_n_dates']})**: "
            f"`{_fmt_pct(rsp)}` (95% date-block bootstrap CI: `[{_fmt_pct(rsl)}, {_fmt_pct(rsh)}]`, 1,000 resamples)",
            f"- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates={res['rank_ic_n_dates']})**: "
            f"`{ric_p:+.4f}` (95% date-block bootstrap CI: `[{ric_l:+.4f}, {ric_h:+.4f}]`, 1,000 resamples)"
            if not np.isnan(ric_p)
            else f"- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates={res['rank_ic_n_dates']})**: `n/a`",
            f"- **Q5-minus-Q1 forward return spread ranked by `edge` (dates={res['q_spread_n_dates']})**: "
            f"`{_fmt_pct(qp)}` (95% date-block bootstrap CI: `[{_fmt_pct(ql)}, {_fmt_pct(qh)}]`, 1,000 resamples)",
            "",
            "## Interpretation",
            "",
            res["interpretation"],
            "",
        ]
    )
    return "\n".join(lines)


def _format_summary_report(results: list[dict[str, Any]]) -> str:
    """Render `reports/signals/signal_summary.md` across all evaluated years."""
    method = results[0]["calibration_method"] if results else settings.SIGNAL_CALIBRATION
    lines: list[str] = [
        "# Step 2.3-S6: Multi-Year Out-of-Sample Signal Evaluation Summary",
        "",
        f"Frozen hyperparameters from `reports/signals/best_params.json`; calibration method `{method}`; each year `Y` trains on `label_end_date < (Y-1)-01-01` and calibrates on `Y-1` (`label_end_date < Y-01-01`).",
        "",
        "| Year | Rows | SELL% | BUY% | Collapse | Macro-F1 | Always-HOLD F1 | ECE Before | ECE After | Rank-IC (Dates) | Q5-Q1 Spread (Dates) | BUY-SELL Spread (Dates) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|",
    ]
    for res in results:
        ce = res["cal_eval"]
        he = res["hold_eval"]
        sh = res["pred_shares"]
        col_str = "PASS" if res["collapse_passed"] else "FAIL"
        ic_str = (
            f"{res['rank_ic_point']:+.4f} [{res['rank_ic_low']:+.4f}, {res['rank_ic_high']:+.4f}] ({res['rank_ic_n_dates']}d)"
            if not np.isnan(res["rank_ic_point"])
            else f"n/a ({res['rank_ic_n_dates']}d)"
        )
        q_str = (
            f"{_fmt_pct(res['q_spread_point'])} [{_fmt_pct(res['q_spread_low'])}, {_fmt_pct(res['q_spread_high'])}] ({res['q_spread_n_dates']}d)"
        )
        ci_str = (
            f"{_fmt_pct(res['spread_point'])} [{_fmt_pct(res['spread_low'])}, {_fmt_pct(res['spread_high'])}] ({res['spread_n_dates']}d)"
        )
        lines.append(
            f"| {res['year']} | {res['n_test']} | {sh['SELL']:.1%} | {sh['BUY']:.1%} | {col_str} | "
            f"{ce['macro_f1']:.4f} | {he['macro_f1']:.4f} | {res['ece_before']:.4f} | {res['ece_after']:.4f} | "
            f"{ic_str} | {q_str} | {ci_str} |"
        )

    lines.extend(["", "## Year-by-Year Notes", ""])
    for res in results:
        lines.append(f"- **{res['year']}**: {res['interpretation']}")
    lines.append("")
    return "\n".join(lines)


def evaluate_year(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    year: int,
    *,
    params_payload: dict[str, Any],
    class_weight: str | None = "balanced",
    calibrate_on_test: bool = False,
    calibration_method: str | None = None,
    seed: int = settings.RANDOM_SEED,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run train + calibration + OOS evaluation for a single test `year`."""
    cal_method = (calibration_method or settings.SIGNAL_CALIBRATION).strip().lower()
    (X_tr, m_tr), (X_cal, m_cal), (X_te, m_te) = split_train_cal_test_by_year(X, meta, year)

    y_tr = m_tr["signal_class"].to_numpy(dtype=int)
    y_cal = m_cal["signal_class"].to_numpy(dtype=int)
    y_te = m_te["signal_class"].to_numpy(dtype=int)
    fwd_te = m_te["fwd_ret_5d"].to_numpy(dtype=float)
    dates_te = pd.to_datetime(m_te.index.get_level_values("trade_date")).date

    model = fit_lgbm(
        X_tr,
        y_tr,
        params=params_payload["params"],
        class_weight=class_weight,
        seed=seed,
    )
    raw_proba_cal = predict_proba(model, X_cal)
    raw_proba_te = predict_proba(model, X_te)
    train_priors = compute_class_priors(y_tr)
    temperature = 1.0

    if cal_method == "prior_temp":
        if calibrate_on_test:
            logger.warning(
                "evaluate_year(%d): --calibrate-on-test enabled (LEAKY break-it mode)", year
            )
            temperature = fit_temperature(y_te, prior_correct(raw_proba_te, train_priors))
        else:
            temperature = fit_temperature(y_cal, prior_correct(raw_proba_cal, train_priors))
        cal_proba_te = apply_temperature(prior_correct(raw_proba_te, train_priors), temperature)
        y_pred_cal, _conf_cal, edge_cal = decide_signal(cal_proba_te, train_priors)
    elif cal_method == "isotonic":
        if calibrate_on_test:
            logger.warning(
                "evaluate_year(%d): --calibrate-on-test enabled (LEAKY break-it mode)", year
            )
            calibrators = fit_calibrators(y_te, raw_proba_te)
        else:
            calibrators = fit_calibrators(y_cal, raw_proba_cal)
        cal_proba_te = apply_calibrators(calibrators, raw_proba_te)
        y_pred_cal = np.argmax(cal_proba_te, axis=1).astype(int)
        edge_cal = (cal_proba_te[:, 2] - cal_proba_te[:, 0]).astype(float)
    else:
        raise ValueError(f"Unsupported calibration_method={cal_method!r}")

    cal_eval = evaluate_predictions(
        y_te, cal_proba_te, fwd_ret=fwd_te, dates=dates_te, y_pred=y_pred_cal
    )
    raw_eval = evaluate_predictions(y_te, raw_proba_te, fwd_ret=fwd_te, dates=dates_te)
    trend_eval = evaluate_predictions(y_te, baseline_trend_rule_proba(X_te), fwd_ret=fwd_te, dates=dates_te)
    _, prior_proba = baseline_prior_random(y_tr, len(y_te), seed=seed)
    prior_eval = evaluate_predictions(y_te, prior_proba, fwd_ret=fwd_te, dates=dates_te)
    hold_eval = evaluate_predictions(y_te, baseline_always_hold_proba(len(y_te)), fwd_ret=fwd_te, dates=dates_te)

    ece_before = expected_calibration_error(y_te, raw_proba_te, n_bins=10)
    ece_after = expected_calibration_error(y_te, cal_proba_te, n_bins=10, y_pred=y_pred_cal)
    rel_df = reliability_table(y_te, cal_proba_te, n_bins=10, y_pred=y_pred_cal)

    buckets = _compute_confidence_buckets(y_te, cal_proba_te, fwd_te, dates_te, y_pred=y_pred_cal)
    spread_point, spread_low, spread_high, spread_n_dates = _compute_buy_sell_spread_ci(
        cal_eval["y_pred"], fwd_te, dates_te, seed=seed
    )
    raw_spread_point, raw_spread_low, raw_spread_high, raw_spread_n_dates = _compute_buy_sell_spread_ci(
        raw_eval["y_pred"], fwd_te, dates_te, seed=seed
    )
    rank_ic_point, rank_ic_low, rank_ic_high, rank_ic_n_dates = _compute_rank_ic_ci(
        edge_cal, fwd_te, dates_te, seed=seed
    )
    q_spread_point, q_spread_low, q_spread_high, q_spread_n_dates = _compute_quintile_spread_ci(
        edge_cal, fwd_te, dates_te, seed=seed
    )

    pred_shares = {
        "SELL": float(np.mean(y_pred_cal == 0)),
        "HOLD": float(np.mean(y_pred_cal == 1)),
        "BUY": float(np.mean(y_pred_cal == 2)),
    }
    min_share = float(settings.SIGNAL_MIN_PRED_SHARE)
    collapse_passed = (pred_shares["SELL"] >= min_share) and (pred_shares["BUY"] >= min_share)

    interpretation = _interpret_result(
        spread_point=spread_point,
        spread_low=spread_low,
        spread_high=spread_high,
        cal_macro_f1=cal_eval["macro_f1"],
        hold_macro_f1=hold_eval["macro_f1"],
        ece_before=ece_before,
        ece_after=ece_after,
        calibration_method=cal_method,
        collapse_passed=collapse_passed,
        rank_ic_point=rank_ic_point,
        rank_ic_low=rank_ic_low,
        rank_ic_high=rank_ic_high,
        q_spread_point=q_spread_point,
        q_spread_low=q_spread_low,
        q_spread_high=q_spread_high,
        calibrate_on_test=calibrate_on_test,
    )

    tr_dates = pd.to_datetime(m_tr.index.get_level_values("trade_date")).date
    cal_dates = pd.to_datetime(m_cal.index.get_level_values("trade_date")).date
    res: dict[str, Any] = {
        "year": year,
        "tune_end": params_payload.get("tune_end"),
        "seed": seed,
        "class_weight": class_weight if class_weight is not None else "None",
        "calibration_method": cal_method,
        "train_priors": train_priors.tolist(),
        "temperature": float(temperature),
        "pred_shares": pred_shares,
        "min_pred_share": min_share,
        "collapse_passed": collapse_passed,
        "calibrate_on_test": calibrate_on_test,
        "n_train": int(len(X_tr)),
        "train_start": str(min(tr_dates)),
        "train_end": str(max(tr_dates)),
        "train_max_label_end": str(pd.to_datetime(m_tr["label_end_date"]).dt.date.max()),
        "n_cal": int(len(X_cal)),
        "cal_start": str(min(cal_dates)),
        "cal_end": str(max(cal_dates)),
        "cal_max_label_end": str(pd.to_datetime(m_cal["label_end_date"]).dt.date.max()),
        "n_test": int(len(X_te)),
        "test_start": str(min(dates_te)),
        "test_end": str(max(dates_te)),
        "cal_eval": cal_eval,
        "raw_eval": raw_eval,
        "trend_eval": trend_eval,
        "prior_eval": prior_eval,
        "hold_eval": hold_eval,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "reliability": rel_df,
        "buckets": buckets,
        "spread_point": spread_point,
        "spread_low": spread_low,
        "spread_high": spread_high,
        "spread_n_dates": spread_n_dates,
        "raw_spread_point": raw_spread_point,
        "raw_spread_low": raw_spread_low,
        "raw_spread_high": raw_spread_high,
        "raw_spread_n_dates": raw_spread_n_dates,
        "rank_ic_point": rank_ic_point,
        "rank_ic_low": rank_ic_low,
        "rank_ic_high": rank_ic_high,
        "rank_ic_n_dates": rank_ic_n_dates,
        "q_spread_point": q_spread_point,
        "q_spread_low": q_spread_low,
        "q_spread_high": q_spread_high,
        "q_spread_n_dates": q_spread_n_dates,
        "interpretation": interpretation,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"signal_test_{year}.md"
    report_path.write_text(_format_year_report(res), encoding="utf-8")
    logger.info(
        "evaluate_year(%d): macro_f1=%.4f ece=%.4f->%.4f spread=%s | wrote %s",
        year,
        cal_eval["macro_f1"],
        ece_before,
        ece_after,
        _fmt_pct(spread_point),
        report_path,
    )
    return res


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.3-S6: Calibrated out-of-sample signal evaluation."
    )
    parser.add_argument(
        "--year",
        type=str,
        default=str(settings.SIGNAL_TEST_YEAR),
        help=f"Test year (e.g. {settings.SIGNAL_TEST_YEAR}) or 'all' (2023..2026 YTD).",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=DEFAULT_PARAMS_PATH,
        help=f"Path to frozen best_params.json (default: {DEFAULT_PARAMS_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output report directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--calibrate-on-test",
        action="store_true",
        help="Break-it mode: fit isotonic calibrators on the test set instead of year-1.",
    )
    parser.add_argument(
        "--class-weight",
        choices=("balanced", "none"),
        default="balanced",
        help="LightGBM class_weight setting ('balanced' or 'none' for Break-it 2).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = _parse_args(argv)
    params_payload = load_frozen_params(args.params_path)
    class_weight: str | None = None if args.class_weight == "none" else "balanced"

    if args.year.strip().lower() == "all":
        years = list(ALL_EVAL_YEARS)
    else:
        years = [int(args.year)]

    max_year = max(years)
    end_date = date(max_year, 12, 31)
    X, meta = load_signal_dataset(end=end_date)

    results: list[dict[str, Any]] = []
    for yr in years:
        res = evaluate_year(
            X,
            meta,
            yr,
            params_payload=params_payload,
            class_weight=class_weight,
            calibrate_on_test=args.calibrate_on_test,
            seed=settings.RANDOM_SEED,
            output_dir=args.output_dir,
        )
        results.append(res)

    if args.year.strip().lower() == "all":
        summary_path = Path(args.output_dir) / "signal_summary.md"
        summary_path.write_text(_format_summary_report(results), encoding="utf-8")
        logger.info("main: wrote multi-year summary to %s", summary_path)

    return results


if __name__ == "__main__":
    all_res = main()
    for r in all_res:
        print(
            f"[{r['year']}] macro_f1={r['cal_eval']['macro_f1']:.4f} "
            f"ECE={r['ece_before']:.4f}->{r['ece_after']:.4f} | {r['interpretation']}"
        )
