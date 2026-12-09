"""
src/signals/explain.py

Step 2.3-S8: Per-stock SHAP explanations in plain English and global/waterfall plots
using `shap.TreeExplainer` on the RAW (uncalibrated) LightGBM classifier.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import settings
from src.signals.dataset_signal import load_signal_dataset
from src.signals.features_signal import SIGNAL_FEATURE_COLUMNS
from src.signals.lgbm_model import fit_lgbm, predict_proba
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = _PROJECT_ROOT / "reports" / "signals" / "best_params.json"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "reports" / "signals"
CLASS_NAMES = {0: "SELL", 1: "HOLD", 2: "BUY"}

_DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _phrase_ma(days: int) -> Callable[[float], str]:
    def _fn(v: float) -> str:
        rel = "above" if v >= 0.0 else "below"
        return f"price is {rel} its {days}-day average"

    return _fn


def _phrase_rsi(v: float) -> str:
    if v < 30.0:
        return "RSI is oversold"
    if v > 70.0:
        return "RSI is overbought"
    return f"RSI is neutral ({v:.1f})"


def _phrase_bb(v: float) -> str:
    if v > 0.8:
        return "price is near the upper Bollinger band"
    if v < 0.2:
        return "price is near the lower Bollinger band"
    return "price is mid-Bollinger band"


def _phrase_beta(v: float) -> str:
    if v > 1.2:
        return "stock has high market beta"
    if v < 0.8:
        return "stock has low market beta"
    return "stock moves in line with the market"


def _phrase_day_of_week(v: float) -> str:
    idx = int(round(v))
    name = _DAY_NAMES[idx] if 0 <= idx < len(_DAY_NAMES) else str(idx)
    return f"day-of-week effect ({name})"


def _phrase_month(v: float) -> str:
    idx = int(round(v)) - 1
    name = _MONTH_NAMES[idx] if 0 <= idx < len(_MONTH_NAMES) else str(int(round(v)))
    return f"calendar seasonality ({name})"


def _phrase_flow(label: str) -> Callable[[float], str]:
    def _fn(v: float) -> str:
        if v > 0.0:
            return f"{label} have been net buyers"
        if v < 0.0:
            return f"{label} have been net sellers"
        return f"{label} flows are flat"

    return _fn


def _phrase_sentiment(v: float) -> str:
    if v > 0.05:
        return "recent news sentiment is positive"
    if v < -0.05:
        return "recent news sentiment is negative"
    return "recent news sentiment is neutral"


FEATURE_PHRASES: dict[str, Callable[[float], str]] = {
    "ma5": _phrase_ma(5),
    "ma20": _phrase_ma(20),
    "ma50": _phrase_ma(50),
    "ma200": _phrase_ma(200),
    "ma20_vs_ma50": lambda v: (
        "the 20-day trend is above the 50-day trend"
        if v >= 0.0
        else "the 20-day trend is below the 50-day trend"
    ),
    "ma50_vs_ma200": lambda v: (
        "the 50-day trend is above the 200-day trend"
        if v >= 0.0
        else "the 50-day trend is below the 200-day trend"
    ),
    "dist_52w_high": lambda v: (
        "price is near its 52-week high"
        if v >= -0.02
        else f"price is {abs(v) * 100:.1f}% below its 52-week high"
    ),
    "ret_5d": lambda v: (
        f"5-day return is positive ({v * 100:+.1f}%)"
        if v >= 0.0
        else f"5-day return is negative ({v * 100:+.1f}%)"
    ),
    "ret_20d": lambda v: (
        f"20-day return is positive ({v * 100:+.1f}%)"
        if v >= 0.0
        else f"20-day return is negative ({v * 100:+.1f}%)"
    ),
    "rsi_14": _phrase_rsi,
    "macd": lambda v: "MACD is positive" if v >= 0.0 else "MACD is negative",
    "macd_hist": lambda v: "MACD momentum is rising" if v >= 0.0 else "MACD momentum is falling",
    "bb_position": _phrase_bb,
    "vol_20d": lambda v: f"20-day volatility is {v * 100:.2f}%/day",
    "vol_60d": lambda v: f"60-day volatility is {v * 100:.2f}%/day",
    "vol_change_20d": lambda v: (
        "trading volume is above its 20-day average"
        if v >= 0.0
        else "trading volume is below its 20-day average"
    ),
    "mdd_60d": lambda v: f"60-day drawdown is {abs(v) * 100:.1f}%",
    "nifty_ret_5d": lambda v: "NIFTY 50 5-day trend is up" if v >= 0.0 else "NIFTY 50 5-day trend is down",
    "nifty_ret_20d": lambda v: "NIFTY 50 20-day trend is up" if v >= 0.0 else "NIFTY 50 20-day trend is down",
    "sector_ret_5d": lambda v: "sector peers are up over 5 days" if v >= 0.0 else "sector peers are down over 5 days",
    "sector_ret_20d": lambda v: "sector peers are up over 20 days" if v >= 0.0 else "sector peers are down over 20 days",
    "rel_nifty_20d": lambda v: (
        "stock is outperforming NIFTY 50 over 20 days"
        if v >= 0.0
        else "stock is lagging NIFTY 50 over 20 days"
    ),
    "rel_sector_20d": lambda v: (
        "stock is outperforming sector peers over 20 days"
        if v >= 0.0
        else "stock is lagging sector peers over 20 days"
    ),
    "beta_60d": _phrase_beta,
    "day_of_week": _phrase_day_of_week,
    "month": _phrase_month,
    "fii_net_5d": _phrase_flow("foreign investors"),
    "dii_net_5d": _phrase_flow("domestic institutions"),
    "sent_3d_mean": _phrase_sentiment,
    "n_articles_3d": lambda v: (
        f"recent news coverage has {int(round(v))} articles"
        if v > 0.0
        else "no recent news coverage"
    ),
}


def phrase_for_feature(feature: str, value: float) -> str:
    """Return a plain-English phrase for `(feature, value)`, falling back safely."""
    if value is None or not np.isfinite(float(value)):
        return f"{feature} is unavailable"
    fn = FEATURE_PHRASES.get(feature)
    if fn is not None:
        return fn(float(value))
    return f"{feature}={float(value):.3g}"


def validate_feature_columns(X: pd.DataFrame) -> None:
    """Raise `ValueError` if `X.columns` does not match `SIGNAL_FEATURE_COLUMNS` in exact order."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(X).__name__}")
    cols = list(X.columns)
    expected = list(SIGNAL_FEATURE_COLUMNS)
    if cols != expected:
        raise ValueError(
            "X columns must match SIGNAL_FEATURE_COLUMNS in exact order. "
            f"Expected {len(expected)} cols starting with {expected[:4]}, got {cols[:4]} (len={len(cols)})."
        )


def normalise_shap_values(
    raw_shap: Any,
    n_rows: int,
    n_features: int,
    n_classes: int = 3,
) -> np.ndarray:
    """
    Normalise SHAP output across `shap` library versions into a single 3D array
    of shape `(n_rows, n_features, n_classes)`:
      - list/tuple of `n_classes` arrays each of shape `(n_rows, n_features)` -> stacked on axis -1
      - 3D ndarray or `shap.Explanation` of shape `(n_rows, n_features, n_classes)` -> validated as-is
    """
    if isinstance(raw_shap, (list, tuple)):
        if len(raw_shap) != n_classes:
            raise ValueError(f"Expected {n_classes} class SHAP arrays, got {len(raw_shap)}")
        parts = []
        for cls_arr in raw_shap:
            a = np.asarray(cls_arr, dtype=float)
            if a.ndim == 1 and n_rows == 1 and len(a) == n_features:
                a = a.reshape(1, n_features)
            if a.shape != (n_rows, n_features):
                raise ValueError(f"Expected per-class SHAP shape {(n_rows, n_features)}, got {a.shape}")
            parts.append(a)
        return np.stack(parts, axis=-1)

    if hasattr(raw_shap, "values"):
        arr = np.asarray(raw_shap.values, dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)

    if arr.ndim == 2 and n_classes == 1 and arr.shape == (n_rows, n_features):
        arr = arr[:, :, None]

    if arr.shape != (n_rows, n_features, n_classes):
        raise ValueError(
            f"Expected normalised SHAP shape {(n_rows, n_features, n_classes)}, got {arr.shape}"
        )
    return arr


def shap_for_rows(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Run `shap.TreeExplainer` on the RAW (uncalibrated) LightGBM classifier `model`
    for rows `X`, returning `(shap_values_3d, base_values)` where `shap_values_3d`
    has shape `(len(X), len(SIGNAL_FEATURE_COLUMNS), 3)` and `base_values` has shape `(3,)`.
    Raises `ValueError` if `X.columns` is not exactly `SIGNAL_FEATURE_COLUMNS` in order.
    """
    validate_feature_columns(X)
    if len(X) == 0:
        return np.empty((0, len(SIGNAL_FEATURE_COLUMNS), 3), dtype=float), np.zeros(3, dtype=float)

    explainer = shap.TreeExplainer(model)
    raw_sv = explainer.shap_values(X)
    shap_arr = normalise_shap_values(
        raw_sv,
        n_rows=len(X),
        n_features=len(SIGNAL_FEATURE_COLUMNS),
        n_classes=3,
    )
    base_values = np.asarray(explainer.expected_value, dtype=float).ravel()
    if len(base_values) != 3:
        raise ValueError(f"Expected 3 base values for 3-class model, got shape {base_values.shape}")

    return shap_arr, base_values


def top_drivers(
    shap_row: np.ndarray,
    x_row: pd.Series | np.ndarray,
    predicted_class: int,
    k: int = 3,
) -> list[dict[str, Any]]:
    """
    Return the top-`k` feature drivers for `predicted_class` sorted by descending `|shap|`.

    Each item is a dict with keys `feature`, `value`, `shap`, `share_pct`, and `direction`.
    `share_pct` is defined as `100.0 * |shap_i| / sum_j |shap_j|` summed over ALL 30
    `SIGNAL_FEATURE_COLUMNS` for `predicted_class` (so top-`k` shares sum to <= 100.0%).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    sv_arr = np.asarray(shap_row, dtype=float)
    if sv_arr.ndim == 2:
        if predicted_class not in (0, 1, 2):
            raise ValueError(f"predicted_class must be 0, 1, or 2, got {predicted_class}")
        sv_cls = sv_arr[:, predicted_class]
    elif sv_arr.ndim == 1:
        sv_cls = sv_arr
    else:
        raise ValueError(f"Expected 1D or 2D shap_row, got shape {sv_arr.shape}")

    n_feats = len(SIGNAL_FEATURE_COLUMNS)
    if len(sv_cls) != n_feats:
        raise ValueError(f"Expected {n_feats} SHAP values, got {len(sv_cls)}")

    if isinstance(x_row, pd.Series):
        x_vals = [float(x_row[col]) for col in SIGNAL_FEATURE_COLUMNS]
    else:
        x_arr = np.asarray(x_row, dtype=float)
        if len(x_arr) != n_feats:
            raise ValueError(f"Expected {n_feats} feature values, got {len(x_arr)}")
        x_vals = [float(v) for v in x_arr]

    total_abs = float(np.sum(np.abs(sv_cls)))
    order = np.argsort(-np.abs(sv_cls), kind="mergesort")[:k]

    drivers: list[dict[str, Any]] = []
    for idx in order:
        feat = SIGNAL_FEATURE_COLUMNS[int(idx)]
        s_val = float(sv_cls[int(idx)])
        share = (100.0 * abs(s_val) / total_abs) if total_abs > 0.0 else 0.0
        drivers.append(
            {
                "feature": feat,
                "value": x_vals[int(idx)],
                "shap": s_val,
                "share_pct": float(share),
                "direction": "positive" if s_val >= 0.0 else "negative",
            }
        )
    return drivers


def explain_text(signal: str, drivers: list[dict[str, Any]]) -> str:
    """Format a plain-English sentence explaining `signal` from its top drivers."""
    if not drivers:
        return f"The model recommends {signal} with no dominant feature drivers."

    parts = [
        f"{phrase_for_feature(d['feature'], d['value'])} ({d['share_pct']:.0f}%)"
        for d in drivers
    ]
    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = f"{parts[0]} and {parts[1]}"
    else:
        joined = ", ".join(parts[:-1]) + f" and {parts[-1]}"
    return f"The model recommends {signal} because {joined}."


def plot_waterfall(
    shap_row: np.ndarray,
    x_row: pd.Series | np.ndarray,
    base_value: float,
    predicted_class: int,
    *,
    symbol: str,
    trade_date: str | date,
    output_path: Path | str = DEFAULT_OUTPUT_DIR / "shap_waterfall_RELIANCE.png",
    max_display: int = 12,
) -> Path:
    """Save a SHAP waterfall plot for one stock row and predicted class."""
    sv_arr = np.asarray(shap_row, dtype=float)
    sv_cls = sv_arr[:, predicted_class] if sv_arr.ndim == 2 else sv_arr
    data_arr = (
        np.asarray([x_row[c] for c in SIGNAL_FEATURE_COLUMNS], dtype=float)
        if isinstance(x_row, pd.Series)
        else np.asarray(x_row, dtype=float)
    )

    exp = shap.Explanation(
        values=sv_cls,
        base_values=float(base_value),
        data=data_arr,
        feature_names=SIGNAL_FEATURE_COLUMNS,
    )
    plt.close("all")
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    plt.title(f"{symbol} ({trade_date}) — {CLASS_NAMES.get(predicted_class, predicted_class)} SHAP Waterfall")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("plot_waterfall: saved %s", out)
    return out


def plot_global_bar(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    *,
    output_path: Path | str = DEFAULT_OUTPUT_DIR / "shap_global.png",
    max_display: int = 15,
) -> Path:
    """Save a global mean-|SHAP| stacked bar plot across classes."""
    validate_feature_columns(X_sample)
    sv_list = [shap_values[:, :, c] for c in range(shap_values.shape[2])]

    plt.close("all")
    shap.summary_plot(
        sv_list,
        X_sample,
        plot_type="bar",
        class_names=[CLASS_NAMES[c] for c in range(shap_values.shape[2])],
        max_display=max_display,
        show=False,
    )
    plt.title("Global Feature Importance (Mean |SHAP| Across Classes)")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("plot_global_bar: saved %s", out)
    return out


def generate_sample_explanations(
    symbols: list[str],
    *,
    params_path: Path | str = DEFAULT_PARAMS_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    test_year: int = settings.SIGNAL_TEST_YEAR,
    max_global_rows: int = 2000,
    seed: int = settings.RANDOM_SEED,
) -> Path:
    """
    Train the Step 2.3-S6 2023 raw LightGBM model (`label_end_date <= 2021-12-31`),
    explain `symbols` on the last `test_year` trading day, generate global + waterfall
    plots, and write `reports/signals/explanations_sample.md`.
    """
    p_path = Path(params_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Frozen params not found: {p_path}")
    params = json.loads(p_path.read_text(encoding="utf-8"))["params"]

    X, meta = load_signal_dataset(end=date(test_year, 12, 31))
    valid_mask = meta["signal_class"].notna() & meta["label_end_date"].notna()
    X = X.loc[valid_mask, SIGNAL_FEATURE_COLUMNS].copy()
    meta = meta.loc[valid_mask].copy()

    trade_dates = pd.Series(pd.to_datetime(meta.index.get_level_values("trade_date")).date, index=meta.index)
    label_ends = pd.to_datetime(meta["label_end_date"]).dt.date

    train_cutoff = date(test_year - 1, 1, 1)  # < 2022-01-01 -> <= 2021-12-31 for 2023
    train_mask = (trade_dates < train_cutoff) & (label_ends < train_cutoff)
    X_train = X.loc[train_mask]
    y_train = meta.loc[train_mask, "signal_class"].to_numpy(dtype=int)

    model = fit_lgbm(X_train, y_train, params=params, class_weight="balanced", seed=seed)

    yr_mask = (trade_dates >= date(test_year, 1, 1)) & (trade_dates <= date(test_year, 12, 31))
    X_year = X.loc[yr_mask]
    if X_year.empty:
        raise ValueError(f"No feature rows found in test_year={test_year}")

    last_date = max(pd.to_datetime(X_year.index.get_level_values("trade_date")).date)
    day_mask = pd.to_datetime(X_year.index.get_level_values("trade_date")).date == last_date
    X_last = X_year.loc[day_mask]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Global bar plot on <= 2000 sampled rows from `test_year`
    if len(X_year) > max_global_rows:
        rng = np.random.default_rng(seed)
        sample_idx = np.sort(rng.choice(len(X_year), size=max_global_rows, replace=False))
        X_global = X_year.iloc[sample_idx]
    else:
        X_global = X_year
    global_shap, _ = shap_for_rows(model, X_global)
    global_plot = plot_global_bar(global_shap, X_global, output_path=out_dir / "shap_global.png")

    # Per-symbol explanations on `last_date`
    norm_syms = [s.strip().upper().removesuffix(".NS") for s in symbols]
    avail_syms = set(X_last.index.get_level_values("symbol"))
    target_syms = [s for s in norm_syms if s in avail_syms]
    if not target_syms:
        raise ValueError(f"None of {norm_syms} present on last {test_year} trading day {last_date}")

    X_targets = X_last.loc[[(s, last_date) for s in target_syms], SIGNAL_FEATURE_COLUMNS]
    target_proba = predict_proba(model, X_targets)
    target_shap, base_vals = shap_for_rows(model, X_targets)

    # Waterfall plot for RELIANCE (or first symbol if RELIANCE omitted)
    wf_sym = "RELIANCE" if "RELIANCE" in target_syms else target_syms[0]
    wf_idx = target_syms.index(wf_sym)
    wf_cls = int(np.argmax(target_proba[wf_idx]))
    wf_plot = plot_waterfall(
        target_shap[wf_idx],
        X_targets.iloc[wf_idx],
        base_value=float(base_vals[wf_cls]),
        predicted_class=wf_cls,
        symbol=wf_sym,
        trade_date=last_date,
        output_path=out_dir / f"shap_waterfall_{wf_sym}.png",
    )

    lines: list[str] = [
        f"# Step 2.3-S8: Per-Stock SHAP Explanations ({last_date})",
        "",
        f"- **Model**: Raw (uncalibrated) S6 LightGBM trained on `label_end_date < {train_cutoff}` ({len(X_train)} rows)",
        f"- **Target date**: `{last_date}` (last `{test_year}` trading day with 5-day label in sample)",
        f"- **Global SHAP plot** ({len(X_global)} sampled `{test_year}` rows): `{global_plot.name}`",
        f"- **Waterfall plot** (`{wf_sym}`): `{wf_plot.name}`",
        "",
    ]

    for i, sym in enumerate(target_syms):
        probs = target_proba[i]
        pred_cls = int(np.argmax(probs))
        sig_name = CLASS_NAMES[pred_cls]
        x_row = X_targets.iloc[i]
        drivers = top_drivers(target_shap[i], x_row, pred_cls, k=3)
        sentence = explain_text(sig_name, drivers)

        lines.extend(
            [
                f"## {sym} — {sig_name}",
                "",
                f"- **Raw probabilities**: SELL={probs[0]:.3f}, HOLD={probs[1]:.3f}, BUY={probs[2]:.3f}",
                f"- **Explanation**: {sentence}",
                "",
                "| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |",
                "|---|---:|---|---:|---:|---|",
            ]
        )
        for d in drivers:
            val_str = f"{d['value']:.4g}" if np.isfinite(d["value"]) else "NaN"
            lines.append(
                f"| `{d['feature']}` | {val_str} | {phrase_for_feature(d['feature'], d['value'])} | "
                f"{d['shap']:+.4f} | {d['share_pct']:.1f}% | {d['direction']} |"
            )
        lines.append("")

    md_path = out_dir / "explanations_sample.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("generate_sample_explanations: wrote %s", md_path)
    return md_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.3-S8: Generate plain-English SHAP explanations and plots."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["RELIANCE", "TCS", "INFY", "HDFCBANK", "ITC"],
        help="Symbols to explain on the last 2023 trading day.",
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
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = _parse_args(argv)
    return generate_sample_explanations(
        args.symbols,
        params_path=args.params_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    out_md = main()
    print(f"Wrote SHAP explanations to {out_md}")
