"""
src/signals/generate_signals.py

Step 2.3-S9: Daily signal generation combining calibrated LightGBM probabilities,
confidence, composite risk rating, and plain-English SHAP explanations, stored
idempotently in TimescaleDB `trading_signals`.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import settings
from src.database.data_store import DataStore
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.sentiment_features import load_daily_sentiment
from src.utils.calendar import is_nse_trading_day
from src.signals.calibrate import (
    apply_calibrators,
    apply_temperature,
    compute_class_priors,
    decide_signal,
    fit_calibrators,
    fit_temperature,
    prior_correct,
)
from src.signals.explain import CLASS_NAMES, explain_text, shap_for_rows, top_drivers
from src.signals.features_signal import SIGNAL_FEATURE_COLUMNS, build_signal_features
from src.signals.labels import make_signal_labels
from src.signals.lgbm_model import fit_lgbm, predict_proba
from src.signals.model_store import (
    DEFAULT_SIGNALS_MODELS_DIR,
    load_latest_signal_bundle,
    save_signal_bundle,
)
from src.signals.risk import risk_scores_for_date
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = _PROJECT_ROOT / "reports" / "signals" / "best_params.json"
CALIB_WINDOW_TRADING_DAYS = 250


def _load_frozen_params(params_path: Path | str = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    path = Path(params_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen hyperparameter file not found: {path}. "
            "Run `python -m src.signals.tune --trials 40` first to tune and freeze parameters."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "params" not in payload or not isinstance(payload["params"], dict):
        raise ValueError(f"Invalid best_params.json at {path}: missing 'params' mapping")
    return payload["params"]


def _filter_upto_date(df: pd.DataFrame | None, cutoff: date) -> pd.DataFrame | None:
    if df is None or df.empty:
        return df
    if isinstance(df.index, pd.MultiIndex) and "trade_date" in df.index.names:
        dates = pd.to_datetime(df.index.get_level_values("trade_date")).date
        return df.loc[dates <= cutoff].copy()
    if "trade_date" in df.columns:
        dates = pd.to_datetime(df["trade_date"]).dt.date
        return df.loc[dates <= cutoff].copy()
    raise ValueError("DataFrame must contain 'trade_date' in index or columns")


def _bundle_is_fresh(
    bundle: dict[str, Any] | None,
    ds_d: date,
    *,
    max_age_days: int,
    expected_params: dict[str, Any],
) -> bool:
    if bundle is None:
        return False
    meta = bundle.get("metadata", {})
    if meta.get("feature_cols") != list(SIGNAL_FEATURE_COLUMNS):
        return False
    if meta.get("params") != expected_params:
        return False
    if meta.get("calibration_method") != settings.SIGNAL_CALIBRATION:
        return False
    if settings.SIGNAL_CALIBRATION == "prior_temp":
        if "train_priors" not in meta or "temperature" not in meta:
            return False

    ref_str = (
        meta.get("calib_date_range", {}).get("end")
        or meta.get("train_date_range", {}).get("end")
    )
    if not ref_str:
        return False
    ref_d = date.fromisoformat(str(ref_str))
    age_days = (ds_d - ref_d).days
    return 0 <= age_days <= max_age_days


def _train_and_save_bundle(
    ds: str,
    ds_d: date,
    X_all: pd.DataFrame,
    panel_upto: pd.DataFrame,
    *,
    best_params: dict[str, Any],
    models_dir: Path | str,
    seed: int = settings.RANDOM_SEED,
    embargo_days: int = settings.SIGNAL_GAP_DAYS,
) -> dict[str, Any]:
    """
    Train LightGBM on expanding window strictly purged before the trailing ~250-day
    calibration window (and with all `label_end_date < ds - embargo`), fit one-vs-rest
    isotonic calibrators, and save the versioned bundle.
    """
    meta_all = make_signal_labels(panel=panel_upto)
    common_idx = X_all.index.intersection(meta_all.index).sort_values()
    X_lab = X_all.loc[common_idx, SIGNAL_FEATURE_COLUMNS]
    meta_lab = meta_all.loc[common_idx]

    valid_mask = meta_lab["signal_class"].notna() & meta_lab["label_end_date"].notna()
    X_lab = X_lab.loc[valid_mask]
    meta_lab = meta_lab.loc[valid_mask]

    trade_dates = pd.Series(
        pd.to_datetime(meta_lab.index.get_level_values("trade_date")).date,
        index=meta_lab.index,
    )
    label_ends = pd.to_datetime(meta_lab["label_end_date"]).dt.date
    embargo_cutoff = ds_d - timedelta(days=embargo_days)

    elig_mask = (trade_dates < ds_d) & (label_ends < embargo_cutoff)
    X_elig = X_lab.loc[elig_mask]
    meta_elig = meta_lab.loc[elig_mask]
    if X_elig.empty:
        raise ValueError(f"No eligible labeled rows before {ds} (embargo_cutoff={embargo_cutoff})")

    elig_trade_dates = pd.Series(
        pd.to_datetime(meta_elig.index.get_level_values("trade_date")).date,
        index=meta_elig.index,
    )
    elig_label_ends = pd.to_datetime(meta_elig["label_end_date"]).dt.date
    unique_dates = sorted(set(elig_trade_dates))

    cal_len = min(CALIB_WINDOW_TRADING_DAYS, max(20, len(unique_dates) // 3))
    if len(unique_dates) <= cal_len + 5:
        raise ValueError(
            f"Insufficient history ({len(unique_dates)} dates) to split expanding train and calibration windows"
        )

    cal_start_d = unique_dates[-cal_len]
    cal_mask = elig_trade_dates >= cal_start_d
    train_mask = (elig_trade_dates < cal_start_d) & (elig_label_ends < cal_start_d)

    X_train = X_elig.loc[train_mask]
    y_train = meta_elig.loc[train_mask, "signal_class"].to_numpy(dtype=int)
    X_cal = X_elig.loc[cal_mask]
    y_cal = meta_elig.loc[cal_mask, "signal_class"].to_numpy(dtype=int)

    if X_train.empty or X_cal.empty:
        raise ValueError(
            f"Empty split for {ds}: train={len(X_train)}, cal={len(X_cal)}"
        )

    assert (elig_label_ends.loc[train_mask] < cal_start_d).all()
    assert (elig_label_ends.loc[cal_mask] < ds_d).all()

    clf = fit_lgbm(
        X_train,
        y_train,
        params=best_params,
        class_weight="balanced",
        seed=seed,
    )
    raw_cal_proba = predict_proba(clf, X_cal)
    cal_method = settings.SIGNAL_CALIBRATION
    train_priors: list[float] | None = None
    temperature: float | None = None

    if cal_method == "prior_temp":
        priors_arr = compute_class_priors(y_train)
        train_priors = priors_arr.tolist()
        temperature = float(fit_temperature(y_cal, prior_correct(raw_cal_proba, priors_arr)))
        calibrators: dict[Any, Any] = {
            "method": "prior_temp",
            "train_priors": train_priors,
            "temperature": temperature,
        }
    else:
        calibrators = fit_calibrators(y_cal, raw_cal_proba)

    tr_dates = elig_trade_dates.loc[train_mask]
    cal_dates = elig_trade_dates.loc[cal_mask]
    train_range = (str(tr_dates.min()), str(tr_dates.max()))
    calib_range = (str(cal_dates.min()), str(cal_dates.max()))

    version = f"{ds}_s{seed}"
    bundle_dir = save_signal_bundle(
        version,
        clf,
        calibrators,
        feature_cols=SIGNAL_FEATURE_COLUMNS,
        train_date_range=train_range,
        calib_date_range=calib_range,
        params=best_params,
        seed=seed,
        base_dir=models_dir,
        calibration_method=cal_method,
        train_priors=train_priors,
        temperature=temperature,
    )
    meta_out: dict[str, Any] = {
        "version": version,
        "feature_cols": list(SIGNAL_FEATURE_COLUMNS),
        "train_date_range": {"start": train_range[0], "end": train_range[1]},
        "calib_date_range": {"start": calib_range[0], "end": calib_range[1]},
        "params": dict(best_params),
        "seed": int(seed),
        "calibration_method": cal_method,
    }
    if train_priors is not None:
        meta_out["train_priors"] = train_priors
    if temperature is not None:
        meta_out["temperature"] = temperature

    return {
        "booster": clf.booster_,
        "calibrators": calibrators,
        "metadata": meta_out,
        "path": bundle_dir,
    }


def generate_for_date(
    ds: str,
    retrain: bool = False,
    *,
    store: Any | None = None,
    models_dir: Path | str = DEFAULT_SIGNALS_MODELS_DIR,
    params_path: Path | str = DEFAULT_PARAMS_PATH,
    panel: pd.DataFrame | None = None,
    index_df: pd.DataFrame | None = None,
    flows_df: pd.DataFrame | None = None,
    sentiment_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Generate daily trading signals as-of `ds` ("YYYY-MM-DD"):
      - Rejects non-trading days (weekends / NSE holidays).
      - Uses only data <= `ds`.
      - Reuses latest model bundle if within `SIGNAL_RETRAIN_MAX_AGE_DAYS`, else retrains
        with frozen `best_params.json` and calibrates on trailing ~250 trading days.
      - Computes calibrated probabilities, confidence, risk score/rating, and top-3 SHAP drivers.
      - Upserts into `trading_signals` via `store.upsert_signals`.
    """
    ds_d = date.fromisoformat(ds)
    if not is_nse_trading_day(ds):
        raise ValueError(
            f"Refusing to generate signals for non-trading day {ds} (weekend or NSE holiday)."
        )

    best_params = _load_frozen_params(params_path)

    own_store = store is None
    active_store = DataStore() if own_store else store

    try:
        if panel is None:
            end_utc = datetime(ds_d.year, ds_d.month, ds_d.day, 23, 59, 59, tzinfo=_IST).astimezone(
                ZoneInfo("UTC")
            )
            panel_raw = load_panel(end=end_utc, store=active_store)
        else:
            panel_raw = panel

        flows_raw = active_store.get_fii_dii(end=ds_d) if flows_df is None else flows_df
        index_raw = load_index() if index_df is None else index_df
        sent_raw = load_daily_sentiment(end_date=ds_d) if sentiment_df is None else sentiment_df

        panel_upto = _filter_upto_date(panel_raw, ds_d)
        index_upto = _filter_upto_date(index_raw, ds_d)
        flows_upto = _filter_upto_date(flows_raw, ds_d)
        sent_upto = _filter_upto_date(sent_raw, ds_d)

        if panel_upto is None or panel_upto.empty:
            logger.warning("generate_for_date(%s): empty OHLCV panel — skipping", ds)
            return {"ds": ds, "skipped": True, "rows_upserted": 0, "signals": pd.DataFrame()}

        X_all = build_signal_features(
            panel=panel_upto,
            index_df=index_upto,
            flows_df=flows_upto,
            sentiment_df=sent_upto,
        )

        panel_dates = pd.to_datetime(panel_upto.index.get_level_values("trade_date")).date
        panel_ds_syms = sorted(set(panel_upto.loc[panel_dates == ds_d].index.get_level_values("symbol")))

        feat_dates = pd.to_datetime(X_all.index.get_level_values("trade_date")).date
        X_ds = X_all.loc[feat_dates == ds_d, SIGNAL_FEATURE_COLUMNS].sort_index()
        feat_ds_syms = set(X_ds.index.get_level_values("symbol")) if not X_ds.empty else set()
        skipped_syms = sorted(set(panel_ds_syms) - feat_ds_syms)
        if skipped_syms:
            logger.info(
                "generate_for_date(%s): skipped %d symbols without features: %s",
                ds,
                len(skipped_syms),
                skipped_syms,
            )

        if X_ds.empty:
            logger.warning("generate_for_date(%s): no feature rows available at %s", ds, ds)
            return {
                "ds": ds,
                "skipped": True,
                "rows_upserted": 0,
                "skipped_symbols": skipped_syms,
                "signals": pd.DataFrame(),
            }

        bundle = None if retrain else load_latest_signal_bundle(base_dir=models_dir)
        did_retrain = False
        if not _bundle_is_fresh(
            bundle,
            ds_d,
            max_age_days=settings.SIGNAL_RETRAIN_MAX_AGE_DAYS,
            expected_params=best_params,
        ):
            bundle = _train_and_save_bundle(
                ds,
                ds_d,
                X_all,
                panel_upto,
                best_params=best_params,
                models_dir=models_dir,
                seed=settings.RANDOM_SEED,
                embargo_days=settings.SIGNAL_GAP_DAYS,
            )
            did_retrain = True

        booster = bundle["booster"]
        calibrators = bundle["calibrators"]
        bundle_meta = bundle["metadata"]
        model_version = str(bundle_meta["version"])
        cal_method = str(bundle_meta.get("calibration_method", "isotonic"))

        raw_proba = np.asarray(booster.predict(X_ds[SIGNAL_FEATURE_COLUMNS]), dtype=float)
        if raw_proba.ndim == 1:
            raw_proba = raw_proba.reshape(-1, 3)

        if cal_method == "prior_temp":
            priors = np.asarray(bundle_meta["train_priors"], dtype=float)
            temp = float(bundle_meta["temperature"])
            cal_proba = apply_temperature(prior_correct(raw_proba, priors), temp)
            pred_classes, confidences, _ = decide_signal(cal_proba, priors)
        else:
            cal_proba = apply_calibrators(calibrators, raw_proba)
            pred_classes = np.argmax(cal_proba, axis=1).astype(int)
            confidences = cal_proba[np.arange(len(cal_proba)), pred_classes]

        risk_df = risk_scores_for_date(ds, panel_upto, index_upto, sent_upto)
        risk_lookup = risk_df.set_index("symbol").to_dict(orient="index")

        shap_vals, _ = shap_for_rows(booster, X_ds[SIGNAL_FEATURE_COLUMNS])

        syms = list(X_ds.index.get_level_values("symbol"))
        rows: list[dict[str, Any]] = []
        for i, sym in enumerate(syms):
            cls_idx = int(pred_classes[i])
            sig_name = CLASS_NAMES[cls_idx]
            p_sell, p_hold, p_buy = (float(cal_proba[i, 0]), float(cal_proba[i, 1]), float(cal_proba[i, 2]))
            confidence = float(confidences[i])

            r_info = risk_lookup.get(sym, {})
            r_score = r_info.get("risk_score", float("nan"))
            r_rating = str(r_info.get("risk_rating", "Unknown"))

            drivers = top_drivers(shap_vals[i], X_ds.iloc[i], cls_idx, k=3)
            explanation = explain_text(
                sig_name,
                drivers,
                shap_row=shap_vals[i],
                x_row=X_ds.iloc[i],
                predicted_class=cls_idx,
            )

            rows.append(
                {
                    "symbol": sym,
                    "trade_date": ds_d,
                    "horizon_days": int(settings.SIGNAL_HORIZON_DAYS),
                    "signal": sig_name,
                    "confidence": confidence,
                    "p_sell": p_sell,
                    "p_hold": p_hold,
                    "p_buy": p_buy,
                    "risk_score": None if not np.isfinite(r_score) else float(r_score),
                    "risk_rating": r_rating,
                    "drivers": drivers,
                    "explanation": explanation,
                    "model_version": model_version,
                }
            )

        signals_df = pd.DataFrame(rows)
        rows_written = active_store.upsert_signals(signals_df)
    finally:
        if own_store and active_store is not None:
            active_store.close()

    logger.info(
        "generate_for_date(%s): generated=%d upserted=%d model_version=%s retrained=%s",
        ds,
        len(signals_df),
        rows_written,
        model_version,
        did_retrain,
    )
    return {
        "ds": ds,
        "skipped": False,
        "model_version": model_version,
        "retrained": did_retrain,
        "rows_upserted": rows_written,
        "skipped_symbols": skipped_syms,
        "signals": signals_df,
    }


def format_signals_table(signals_df: pd.DataFrame) -> str:
    """Format generated signals and append `SEBI_DISCLAIMER`."""
    if signals_df is None or signals_df.empty:
        return f"No signals generated.\n\n{settings.SEBI_DISCLAIMER}"

    display = signals_df[
        ["symbol", "trade_date", "signal", "confidence", "p_sell", "p_hold", "p_buy", "risk_score", "risk_rating"]
    ].copy()
    display["confidence"] = display["confidence"].map(lambda v: f"{float(v):.3f}")
    for col in ("p_sell", "p_hold", "p_buy"):
        display[col] = display[col].map(lambda v: f"{float(v):.3f}")
    display["risk_score"] = display["risk_score"].map(
        lambda v: "n/a" if v is None or pd.isna(v) else f"{float(v):.1f}"
    )
    return f"{display.to_string(index=False)}\n\n{settings.SEBI_DISCLAIMER}"


def _parse_args(argv: list[str] | None = None, prog: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Step 2.3-S9: Generate daily calibrated trading signals and store in TimescaleDB.",
    )
    parser.add_argument(
        "--ds",
        required=True,
        help="Trading date YYYY-MM-DD (rejects weekends and NSE holidays).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining even if latest saved model is within SIGNAL_RETRAIN_MAX_AGE_DAYS.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    prog: str | None = None,
    *,
    _return_result: bool = False,
) -> int | tuple[int, dict[str, Any] | None]:
    args = _parse_args(argv, prog=prog)
    try:
        res = generate_for_date(args.ds, retrain=args.retrain)
    except (ValueError, FileNotFoundError) as exc:
        logger.error("generate-signals aborted: %s", exc)
        return (1, None) if _return_result else 1

    table_str = format_signals_table(res.get("signals", pd.DataFrame()))
    if not _return_result:
        logger.info("Daily trading signals for %s:\n%s", args.ds, table_str)
    return (0, res) if _return_result else 0


if __name__ == "__main__":
    rc, result = main(_return_result=True)
    if rc == 0 and result is not None:
        print(format_signals_table(result.get("signals", pd.DataFrame())))
    sys.exit(rc)
