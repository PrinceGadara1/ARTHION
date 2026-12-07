"""
src/forecasting/baselines.py

Step 2.2-S2: Naive and statistical forecasting baselines evaluated over the
WF_TEST_START..WF_TEST_END window for one symbol:
  - always_up (direction = +1 every day)
  - persistence (tomorrow's direction = today's direction)
  - random_walk (next-day close forecast = today's close)
  - ARIMA(1,0,1) on returns (or price for Break 1), refit every WF_RETRAIN_EVERY_DAYS

Writes reports/forecasting/baselines_eda.md.

Run directly:
    python -m src.forecasting.baselines
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
import time
from typing import Any
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from config import settings
from src.database.data_store import DataStore
from src.forecasting.eda_timeseries import (
    EDA_SYMBOLS,
    build_adf_table,
    load_eda_symbol_frames,
    prepare_price_and_returns,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REPORT_PATH = settings.PROJECT_ROOT / "reports" / "forecasting" / "baselines_eda.md"


def directional_accuracy(actual_up: np.ndarray, pred_up: np.ndarray) -> float:
    """Fraction of test days where predicted direction matches actual direction."""
    if len(actual_up) == 0:
        return float("nan")
    return float(np.mean(np.asarray(actual_up, dtype=int) == np.asarray(pred_up, dtype=int)))


def close_mae(actual_close: np.ndarray, pred_close: np.ndarray) -> float:
    """Mean Absolute Error of next-day close price forecasts."""
    if len(actual_close) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(actual_close, dtype=float) - np.asarray(pred_close, dtype=float))))


def evaluate_naive_baselines(
    df: pd.DataFrame,
    *,
    test_start: str = settings.WF_TEST_START,
    test_end: str = settings.WF_TEST_END,
) -> list[dict[str, Any]]:
    """
    Evaluate always_up, persistence, and random_walk on WF_TEST_START..WF_TEST_END.
    Expects prepared DataFrame sorted ascending by trade_date with close and log_return.
    """
    start_d = date.fromisoformat(test_start)
    end_d = date.fromisoformat(test_end)

    work = df.copy().reset_index(drop=True)
    work["prev_close"] = work["close"].shift(1)
    work["prev_log_return"] = work["log_return"].shift(1)

    mask = (
        (work["trade_date"] >= start_d)
        & (work["trade_date"] <= end_d)
        & work["prev_close"].notna()
        & work["prev_log_return"].notna()
    )
    test_df = work.loc[mask].reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No test rows found in {test_start}..{test_end}")

    actual_close = test_df["close"].to_numpy(dtype=float)
    prev_close = test_df["prev_close"].to_numpy(dtype=float)
    actual_up = (actual_close > prev_close).astype(int)
    n_days = len(test_df)

    # 1. always_up
    always_up_pred = np.ones(n_days, dtype=int)

    # 2. persistence: tomorrow's direction = today's direction
    persistence_pred = (test_df["prev_log_return"].to_numpy(dtype=float) > 0.0).astype(int)

    # 3. random_walk: next-day close = today's close
    rw_pred_close = prev_close

    return [
        {
            "model": "always_up",
            "n_days": n_days,
            "directional_accuracy": directional_accuracy(actual_up, always_up_pred),
            "close_mae": None,
            "elapsed_sec": 0.0,
        },
        {
            "model": "persistence",
            "n_days": n_days,
            "directional_accuracy": directional_accuracy(actual_up, persistence_pred),
            "close_mae": None,
            "elapsed_sec": 0.0,
        },
        {
            "model": "random_walk",
            "n_days": n_days,
            "directional_accuracy": None,
            "close_mae": close_mae(actual_close, rw_pred_close),
            "elapsed_sec": 0.0,
        },
    ]


def evaluate_arima_walk_forward(
    df: pd.DataFrame,
    *,
    order: tuple[int, int, int] = (1, 0, 1),
    target_mode: str = "returns",
    test_start: str = settings.WF_TEST_START,
    test_end: str = settings.WF_TEST_END,
    train_window_days: int = settings.WF_TRAIN_WINDOW_DAYS,
    retrain_every_days: int = settings.WF_RETRAIN_EVERY_DAYS,
    gap_days: int = settings.WF_GAP_DAYS,
) -> dict[str, Any]:
    """
    Walk-forward 1-step-ahead ARIMA evaluation, refitting every retrain_every_days.
    target_mode='returns' fits on daily log returns and converts to close forecast;
    target_mode='price' fits directly on close levels (Break 1 comparison).
    """
    if target_mode not in {"returns", "price"}:
        raise ValueError(f"target_mode must be 'returns' or 'price', got {target_mode!r}")

    start_d = date.fromisoformat(test_start)
    end_d = date.fromisoformat(test_end)

    work = df.copy().reset_index(drop=True)
    test_indices = [
        idx
        for idx in range(1, len(work))
        if start_d <= work.at[idx, "trade_date"] <= end_d
    ]
    if not test_indices:
        raise ValueError(f"No test indices found in {test_start}..{test_end}")

    series_col = "log_return" if target_mode == "returns" else "close"
    values = work[series_col].to_numpy(dtype=float)
    closes = work["close"].to_numpy(dtype=float)

    preds_close: list[float] = []
    preds_up: list[int] = []
    actuals_close: list[float] = []
    actuals_up: list[int] = []

    fitted_res = None
    last_refit_origin = -1
    t0 = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step, idx in enumerate(test_indices):
            origin = idx - 1
            if fitted_res is None or step % retrain_every_days == 0:
                train_end_incl = origin - max(0, gap_days - 1)
                train_start_incl = max(0, train_end_incl - train_window_days + 1)
                train_slice = values[train_start_incl : train_end_incl + 1]
                train_slice = train_slice[~np.isnan(train_slice)]
                if len(train_slice) < 30:
                    raise ValueError(f"Insufficient training points ({len(train_slice)}) before {work.at[idx, 'trade_date']}")
                fitted_res = ARIMA(train_slice, order=order).fit()
                last_refit_origin = origin

            if origin == last_refit_origin:
                forecast_val = float(fitted_res.forecast(steps=1)[0])
            else:
                new_obs = values[last_refit_origin + 1 : origin + 1]
                new_obs = new_obs[~np.isnan(new_obs)]
                applied_res = fitted_res.append(new_obs) if len(new_obs) > 0 else fitted_res
                forecast_val = float(applied_res.forecast(steps=1)[0])

            prev_c = float(closes[origin])
            actual_c = float(closes[idx])
            if target_mode == "returns":
                pred_c = prev_c * float(np.exp(forecast_val))
                pred_u = int(forecast_val > 0.0)
            else:
                pred_c = forecast_val
                pred_u = int(pred_c > prev_c)

            preds_close.append(pred_c)
            preds_up.append(pred_u)
            actuals_close.append(actual_c)
            actuals_up.append(int(actual_c > prev_c))

    elapsed = time.perf_counter() - t0
    label = f"ARIMA{order} ({target_mode})"
    return {
        "model": label,
        "n_days": len(test_indices),
        "directional_accuracy": directional_accuracy(np.array(actuals_up), np.array(preds_up)),
        "close_mae": close_mae(np.array(actuals_close), np.array(preds_close)),
        "elapsed_sec": elapsed,
    }


def format_baselines_eda_report(
    symbol: str,
    adf_table: pd.DataFrame | None,
    baseline_results: list[dict[str, Any]],
    *,
    test_start: str = settings.WF_TEST_START,
    test_end: str = settings.WF_TEST_END,
    train_window_days: int = settings.WF_TRAIN_WINDOW_DAYS,
    retrain_every_days: int = settings.WF_RETRAIN_EVERY_DAYS,
) -> str:
    """Format ADF EDA table and baseline evaluation results as Markdown."""
    lines: list[str] = [
        "# Step 2.2-S2: Time-Series EDA & Forecasting Baselines",
        "",
        f"- **Baseline symbol**: `{symbol}`",
        f"- **Test window**: `{test_start}` to `{test_end}`",
        f"- **Train window**: `{train_window_days}` trading days (refit every `{retrain_every_days}` days, gap `{settings.WF_GAP_DAYS}`)",
        "",
    ]

    if adf_table is not None and not adf_table.empty:
        lines.extend(
            [
                "## ADF Stationarity Test (Price Level vs Daily Log Return)",
                "| Symbol | Rows | Price ADF Stat | Price p-value | Log Return ADF Stat | Log Return p-value |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, row in adf_table.iterrows():
            lines.append(
                f"| {row['symbol']} | {int(row['n_rows'])} | "
                f"{row['price_adf_stat']:.4f} | {row['price_p_value']:.4f} | "
                f"{row['return_adf_stat']:.4f} | {row['return_p_value']:.4e} |"
            )
        lines.append("")

    lines.extend(
        [
            f"## Baseline Evaluation ({symbol})",
            "| Model | Test Days | Directional Accuracy | Next-Day Close MAE | Elapsed (s) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for res in baseline_results:
        dir_str = f"{res['directional_accuracy']:.2%}" if res["directional_accuracy"] is not None else "—"
        mae_str = f"{res['close_mae']:.4f}" if res["close_mae"] is not None else "—"
        lines.append(
            f"| {res['model']} | {res['n_days']} | {dir_str} | {mae_str} | {res['elapsed_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Key Takeaways",
            "- Price levels are non-stationary (high ADF p-values); daily log returns are stationary (p < 0.01).",
            "- Returns show near-zero autocorrelation (near random walk), while squared returns exhibit volatility clustering.",
            "- `always_up` captures long-term equity drift and serves as the directional bar to beat.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_baselines(
    *,
    symbol: str = "RELIANCE",
    order: tuple[int, int, int] = (1, 0, 1),
    target_mode: str = "returns",
    output_path: Path = DEFAULT_REPORT_PATH,
) -> list[dict[str, Any]]:
    """Load DB data, evaluate baselines + ARIMA, and write baselines_eda.md."""
    clean_symbol = symbol.strip().upper()
    if clean_symbol.endswith((".NS", ".BO")):
        clean_symbol = clean_symbol[:-3]

    with DataStore() as store:
        raw_df = store.get_ohlcv(clean_symbol)

    sym_df = prepare_price_and_returns(raw_df)
    if sym_df.empty:
        raise ValueError(f"No OHLCV rows found in TimescaleDB for {clean_symbol}")

    naive_results = evaluate_naive_baselines(sym_df)
    arima_result = evaluate_arima_walk_forward(
        sym_df,
        order=order,
        target_mode=target_mode,
    )
    results = [*naive_results, arima_result]

    adf_symbols = list(dict.fromkeys([*EDA_SYMBOLS, clean_symbol]))
    adf_frames = load_eda_symbol_frames(adf_symbols)
    adf_table = build_adf_table(adf_frames)

    report = format_baselines_eda_report(clean_symbol, adf_table, results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    for r in results:
        logger.info(
            "%-22s days=%d  dir_acc=%s  mae=%s  time=%.2fs",
            r["model"],
            r["n_days"],
            f"{r['directional_accuracy']:.2%}" if r["directional_accuracy"] is not None else "N/A",
            f"{r['close_mae']:.4f}" if r["close_mae"] is not None else "N/A",
            r["elapsed_sec"],
        )
    logger.info("Saved baselines report to %s", output_path)
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2-S2 baseline models and write baselines_eda.md.",
    )
    parser.add_argument("--symbol", type=str, default="RELIANCE", help="Bare NSE symbol (default: RELIANCE)")
    parser.add_argument("--order", type=int, nargs=3, default=[1, 0, 1], metavar=("P", "D", "Q"), help="ARIMA(p,d,q) order")
    parser.add_argument("--target", choices=["returns", "price"], default="returns", help="Fit ARIMA on log returns or price level")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH, help=f"Report path (default: {DEFAULT_REPORT_PATH})")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_baselines(
        symbol=args.symbol,
        order=tuple(args.order),
        target_mode=args.target,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
