"""
src/forecasting/predict_latest.py

Step 2.2-S10: Idempotent daily prediction runner for date ds ("YYYY-MM-DD").
Skips weekends and NSE holidays, trains final XGBoost & PriceLSTM on the
trailing WF_TRAIN_WINDOW_DAYS strictly before ds, saves versioned artifacts
via registry.py, builds features as-of ds, and upserts next-day predictions
into TimescaleDB price_predictions.

Run directly:
    python main.py predict-prices --ds 2026-12-04
    python -m src.forecasting.predict_latest --ds 2026-12-04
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
from config.nse_holidays import NSE_HOLIDAYS
from src.database.data_store import DataStore
from src.forecasting.dataset import load_index, load_panel
from src.forecasting.features import (
    FEATURE_COLUMNS,
    align_features_and_targets,
    build_features,
    make_targets,
)
from src.forecasting.lstm_data import LSTM_FEATURE_COLUMNS, SeqDataset, build_lstm_features
from src.forecasting.lstm_model import (
    _prepare_train_val_datasets,
    predict_price_lstm,
    train_price_lstm,
)
from src.forecasting.metrics import directional_accuracy
from src.forecasting.registry import DEFAULT_MODELS_DIR, save_model
from src.forecasting.xgb_model import fit_xgb_pair
from src.utils.logger import get_logger

logger = get_logger(__name__)


def is_nse_trading_day(ds: str) -> bool:
    """Return True if *ds* (YYYY-MM-DD) is a weekday and not in NSE_HOLIDAYS."""
    d = date.fromisoformat(ds)
    if d.weekday() >= 5:
        return False
    if ds in NSE_HOLIDAYS:
        return False
    return True


def _filter_panel_upto(df: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Filter a panel or index DataFrame strictly to trade_date <= cutoff."""
    if df is None or df.empty:
        return df.copy()
    if isinstance(df.index, pd.MultiIndex) and "trade_date" in df.index.names:
        dt_vals = pd.to_datetime(df.index.get_level_values("trade_date")).date
        return df.loc[dt_vals <= cutoff].copy()
    if "trade_date" in df.columns:
        dt_vals = pd.to_datetime(df["trade_date"]).dt.date
        return df.loc[dt_vals <= cutoff].copy()
    raise ValueError("DataFrame must have 'trade_date' in index or columns")


def _extract_panel_dates(panel: pd.DataFrame) -> list[date]:
    if isinstance(panel.index, pd.MultiIndex) and "trade_date" in panel.index.names:
        raw = panel.index.get_level_values("trade_date")
    else:
        raw = panel["trade_date"]
    return sorted({pd.Timestamp(d).date() for d in raw})


def predict_for_date(
    ds: str,
    *,
    store: DataStore | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    panel: pd.DataFrame | None = None,
    index_df: pd.DataFrame | None = None,
    train_window: int = settings.WF_TRAIN_WINDOW_DAYS,
    gap: int = settings.WF_GAP_DAYS,
    seq_len: int = settings.SEQ_LEN,
    max_epochs: int = settings.LSTM_MAX_EPOCHS,
    batch_size: int = settings.LSTM_BATCH_SIZE,
) -> dict[str, Any]:
    """
    Train final XGBoost & PriceLSTM on the last *train_window* trading days
    strictly before *ds*, predict for the NEXT trading day using features as-of
    *ds*, save versioned models, and upsert rows into price_predictions.
    """
    target_date = date.fromisoformat(ds)
    if not is_nse_trading_day(ds):
        logger.info(
            "predict_for_date(%s): not a trading day (weekend or NSE holiday) — skipping (0 rows written)",
            ds,
        )
        return {"ds": ds, "skipped": True, "reason": "not a trading day", "rows_upserted": 0}

    raw_panel = panel if panel is not None else load_panel()
    raw_index = index_df if index_df is not None else load_index()

    panel_upto = _filter_panel_upto(raw_panel, target_date)
    index_upto = _filter_panel_upto(raw_index, target_date) if raw_index is not None else None

    all_dates = _extract_panel_dates(panel_upto)
    if target_date not in set(all_dates):
        logger.warning(
            "predict_for_date(%s): no OHLCV rows found for %s — skipping (0 rows written)",
            ds,
            ds,
        )
        return {"ds": ds, "skipped": True, "reason": "no ohlcv rows for ds", "rows_upserted": 0}

    pos_ds = all_dates.index(target_date)
    train_end_idx = pos_ds - max(1, int(gap))
    if train_end_idx < 0:
        raise ValueError(f"Not enough history before {ds} to build training window (gap={gap})")

    train_start_idx = max(0, train_end_idx - int(train_window) + 1)
    train_dates = all_dates[train_start_idx : train_end_idx + 1]
    train_date_set = set(train_dates)
    train_range = (train_dates[0].isoformat(), train_dates[-1].isoformat())
    version = f"{ds}_w{len(train_dates)}_s{settings.RANDOM_SEED}"

    logger.info(
        "predict_for_date(%s): train_window=%s..%s (%d dates) | version=%s",
        ds,
        train_range[0],
        train_range[1],
        len(train_dates),
        version,
    )

    targets = make_targets(panel_upto)

    # --- 1. XGBoost ---
    xgb_feats = build_features(
        panel_upto, index_df=index_upto, sector_map=settings.NIFTY_50_SECTORS
    )
    X_xgb, y_xgb = align_features_and_targets(xgb_feats, targets)
    xgb_train_mask = pd.Series(
        X_xgb.index.get_level_values("trade_date"), index=X_xgb.index
    ).isin(train_date_set)
    xgb_train = X_xgb.join(y_xgb).loc[xgb_train_mask]

    xgb_ds_mask = pd.Series(
        xgb_feats.index.get_level_values("trade_date"), index=xgb_feats.index
    ) == target_date
    xgb_pred_X = xgb_feats.loc[xgb_ds_mask]
    if xgb_pred_X.empty:
        raise ValueError(f"No valid XGBoost feature rows for {ds}")

    clf, reg = fit_xgb_pair(xgb_train, FEATURE_COLUMNS, seed=settings.RANDOM_SEED)
    xgb_prob = clf.predict_proba(xgb_pred_X[FEATURE_COLUMNS])[:, 1].astype(float)
    xgb_ret = reg.predict(xgb_pred_X[FEATURE_COLUMNS]).astype(float)
    xgb_train_acc = directional_accuracy(
        xgb_train["target_up"].to_numpy(dtype=int),
        (clf.predict_proba(xgb_train[FEATURE_COLUMNS])[:, 1] >= 0.5).astype(int),
    )

    save_model(
        "xgb",
        version,
        {"clf": clf, "reg": reg},
        feature_cols=FEATURE_COLUMNS,
        train_date_range=train_range,
        seed=settings.RANDOM_SEED,
        headline_metrics={
            "train_dir_acc": round(float(xgb_train_acc), 6),
            "n_train_rows": int(len(xgb_train)),
            "n_pred_symbols": int(len(xgb_pred_X)),
        },
        base_dir=models_dir,
    )

    # --- 2. PriceLSTM ---
    lstm_feats = build_lstm_features(
        panel_upto, index_df=index_upto, sector_map=settings.NIFTY_50_SECTORS
    )
    X_lstm, y_lstm = align_features_and_targets(lstm_feats, targets)
    lstm_train_mask = pd.Series(
        X_lstm.index.get_level_values("trade_date"), index=X_lstm.index
    ).isin(train_date_set)
    lstm_train = X_lstm.join(y_lstm).loc[lstm_train_mask]

    scaler, train_ds, val_ds = _prepare_train_val_datasets(
        lstm_train,
        LSTM_FEATURE_COLUMNS,
        seq_len=seq_len,
        shuffle_labels=False,
        seed=settings.RANDOM_SEED,
    )
    lstm_model, lstm_history = train_price_lstm(
        train_ds,
        input_size=len(LSTM_FEATURE_COLUMNS),
        val_ds=val_ds,
        max_epochs=max_epochs,
        batch_size=batch_size,
        num_threads=settings.LSTM_NUM_THREADS,
        seed=settings.RANDOM_SEED,
    )

    scaled_ctx = scaler.transform(lstm_feats[LSTM_FEATURE_COLUMNS])
    dummy_targets = pd.DataFrame(
        {
            "target_up": np.zeros(len(scaled_ctx), dtype=np.float32),
            "target_ret_next": np.zeros(len(scaled_ctx), dtype=np.float32),
        },
        index=scaled_ctx.index,
    )
    pred_ds = SeqDataset(
        scaled_ctx,
        dummy_targets,
        seq_len=seq_len,
        feature_cols=LSTM_FEATURE_COLUMNS,
        valid_dates=[target_date],
    )
    lstm_prob, lstm_ret = predict_price_lstm(lstm_model, pred_ds, batch_size=batch_size)
    lstm_idx = pred_ds.sample_index()

    save_model(
        "lstm",
        version,
        lstm_model,
        feature_cols=LSTM_FEATURE_COLUMNS,
        train_date_range=train_range,
        seed=settings.RANDOM_SEED,
        headline_metrics={
            "best_epoch": int(lstm_history["best_epoch"]),
            "best_val_loss": float(lstm_history["best_val_loss"]),
            "n_train_windows": int(len(train_ds)),
            "n_pred_symbols": int(len(lstm_idx)),
        },
        scaler=scaler,
        extra={"seq_len": int(seq_len)},
        base_dir=models_dir,
    )

    # --- 3. Assemble & Upsert into price_predictions ---
    xgb_syms = xgb_pred_X.index.get_level_values("symbol")
    lstm_syms = lstm_idx.get_level_values("symbol")

    xgb_out = pd.DataFrame(
        {
            "symbol": list(xgb_syms),
            "trade_date": target_date,
            "model_name": "xgb",
            "horizon_days": int(settings.FORECAST_HORIZON_DAYS),
            "prob_up": xgb_prob,
            "pred_return": xgb_ret,
            "model_version": version,
        }
    )
    lstm_out = pd.DataFrame(
        {
            "symbol": list(lstm_syms),
            "trade_date": target_date,
            "model_name": "lstm",
            "horizon_days": int(settings.FORECAST_HORIZON_DAYS),
            "prob_up": lstm_prob,
            "pred_return": lstm_ret,
            "model_version": version,
        }
    )
    all_preds = pd.concat([xgb_out, lstm_out], ignore_index=True)

    if store is not None:
        rows_written = store.upsert_predictions(all_preds)
    else:
        with DataStore() as active_store:
            rows_written = active_store.upsert_predictions(all_preds)

    logger.info(
        "predict_for_date(%s): upserted %d rows (xgb=%d, lstm=%d, version=%s)",
        ds,
        rows_written,
        len(xgb_out),
        len(lstm_out),
        version,
    )
    return {
        "ds": ds,
        "skipped": False,
        "version": version,
        "rows_upserted": rows_written,
        "n_xgb": len(xgb_out),
        "n_lstm": len(lstm_out),
    }


def _parse_args(argv: list[str] | None = None, prog: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Step 2.2-S10: train final XGBoost & PriceLSTM as-of --ds and upsert next-day predictions.",
    )
    parser.add_argument(
        "--ds",
        required=True,
        help="Trading date (YYYY-MM-DD) features are as-of (predicts the NEXT trading day).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    args = _parse_args(argv, prog=prog)
    predict_for_date(args.ds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
