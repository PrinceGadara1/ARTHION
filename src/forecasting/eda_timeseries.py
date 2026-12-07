"""
src/forecasting/eda_timeseries.py

Step 2.2-S2: Exploratory time-series analysis on NIFTY 50 daily OHLCV closes.
Loads RELIANCE, TCS, HDFCBANK, ITC, INFY via DataStore.get_ohlcv, computes
ADF stationarity p-values on price level vs daily log returns, and saves
ACF/PACF and seasonal decomposition PNGs to reports/forecasting/.

Run directly:
    python -m src.forecasting.eda_timeseries
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from config import settings
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST_TZ = "Asia/Kolkata"
EDA_SYMBOLS = ["RELIANCE", "TCS", "HDFCBANK", "ITC", "INFY"]
DEFAULT_REPORT_DIR = settings.PROJECT_ROOT / "reports" / "forecasting"


def prepare_price_and_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert UTC timestamps to IST trade_date, clean close prices, and compute
    daily log returns and squared log returns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["trade_date", "close", "log_return", "sq_return"])

    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], utc=True)
        out["trade_date"] = ts.dt.tz_convert(IST_TZ).dt.date
    elif "trade_date" in out.columns:
        out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
    else:
        raise ValueError("DataFrame must contain 'timestamp' or 'trade_date'")

    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["trade_date", "close"])
    out = out[out["close"] > 0]
    out = out.sort_values("trade_date", kind="mergesort")
    out = out.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)

    out["log_return"] = np.log(out["close"] / out["close"].shift(1))
    out["sq_return"] = out["log_return"] ** 2
    return out[["trade_date", "close", "log_return", "sq_return"]]


def run_adf_test(series: pd.Series) -> dict[str, float]:
    """
    Run Augmented Dickey-Fuller test (constant trend, AIC lag selection).
    """
    clean = pd.Series(series).dropna().astype(float)
    if len(clean) < 20 or clean.nunique() <= 1:
        return {
            "adf_stat": float("nan"),
            "p_value": float("nan"),
            "used_lag": 0,
            "n_obs": int(len(clean)),
        }

    stat, p_value, used_lag, n_obs, _, _ = adfuller(
        clean.values, autolag="AIC", result_object=False
    )
    return {
        "adf_stat": float(stat),
        "p_value": float(p_value),
        "used_lag": int(used_lag),
        "n_obs": int(n_obs),
    }


def build_adf_table(symbol_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute ADF test statistics and p-values on close price vs log return
    for each symbol.
    """
    rows: list[dict[str, Any]] = []
    for symbol, df in symbol_frames.items():
        if df.empty:
            rows.append(
                {
                    "symbol": symbol,
                    "n_rows": 0,
                    "price_adf_stat": float("nan"),
                    "price_p_value": float("nan"),
                    "return_adf_stat": float("nan"),
                    "return_p_value": float("nan"),
                }
            )
            continue

        price_res = run_adf_test(df["close"])
        ret_res = run_adf_test(df["log_return"])
        rows.append(
            {
                "symbol": symbol,
                "n_rows": int(len(df)),
                "price_adf_stat": price_res["adf_stat"],
                "price_p_value": price_res["p_value"],
                "return_adf_stat": ret_res["adf_stat"],
                "return_p_value": ret_res["p_value"],
            }
        )
    return pd.DataFrame(rows)


def plot_acf_pacf_grid(
    symbol_frames: dict[str, pd.DataFrame],
    *,
    column: str,
    title_prefix: str,
    output_path: Path,
    lags: int = 30,
) -> Path:
    """
    Plot ACF and PACF panels for each symbol in a multi-row grid and save PNG.
    """
    valid_items = [
        (sym, df[column].dropna())
        for sym, df in symbol_frames.items()
        if not df.empty and len(df[column].dropna()) > 10
    ]
    if not valid_items:
        raise ValueError(f"No valid series available to plot {column}")

    n_rows = len(valid_items)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 2.8 * n_rows), squeeze=False)
    for row_idx, (sym, series) in enumerate(valid_items):
        max_lags = min(lags, max(2, len(series) // 2 - 1))
        plot_acf(series.values, lags=max_lags, zero=False, ax=axes[row_idx, 0])
        axes[row_idx, 0].set_title(f"{sym} — {title_prefix} ACF")

        plot_pacf(series.values, lags=max_lags, zero=False, method="ywm", ax=axes[row_idx, 1])
        axes[row_idx, 1].set_title(f"{sym} — {title_prefix} PACF")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_seasonal_decomposition(
    symbol: str,
    df: pd.DataFrame,
    output_path: Path,
    period: int = 252,
) -> Path:
    """
    Plot multiplicative seasonal decomposition of close prices for one symbol.
    """
    series = pd.Series(
        df["close"].values,
        index=pd.to_datetime(df["trade_date"]),
        name=symbol,
    ).dropna()
    if len(series) < 10:
        raise ValueError(f"Insufficient rows for seasonal_decompose on {symbol}")

    effective_period = period if len(series) >= 2 * period else max(5, len(series) // 3)
    decomp = seasonal_decompose(series, model="multiplicative", period=effective_period)

    fig = decomp.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(f"{symbol} Close — Seasonal Decomposition (period={effective_period})", y=1.01)
    fig.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_eda_symbol_frames(symbols: list[str] = EDA_SYMBOLS) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV rows from TimescaleDB via DataStore.get_ohlcv and prepare returns.
    """
    with DataStore() as store:
        raw_df = store.get_ohlcv(symbols)

    grouped = (
        {str(sym): grp.reset_index(drop=True) for sym, grp in raw_df.groupby("symbol", sort=False)}
        if not raw_df.empty
        else {}
    )
    return {
        sym: prepare_price_and_returns(grouped.get(sym, pd.DataFrame()))
        for sym in symbols
    }


def run_eda(
    symbols: list[str] = EDA_SYMBOLS,
    output_dir: Path = DEFAULT_REPORT_DIR,
) -> pd.DataFrame:
    """
    Run ADF stationarity checks and generate ACF/PACF and seasonal_decompose PNGs.
    """
    output_dir = Path(output_dir)
    logger.info("Running time-series EDA for symbols: %s", symbols)

    symbol_frames = load_eda_symbol_frames(symbols)
    adf_table = build_adf_table(symbol_frames)

    logger.info("ADF p-value table (price level vs daily log return):\n%s", adf_table.to_string(index=False))

    ret_plot = plot_acf_pacf_grid(
        symbol_frames,
        column="log_return",
        title_prefix="Log Return",
        output_path=output_dir / "eda_returns_acf_pacf.png",
    )
    sq_plot = plot_acf_pacf_grid(
        symbol_frames,
        column="sq_return",
        title_prefix="Squared Return",
        output_path=output_dir / "eda_sq_returns_acf_pacf.png",
    )

    lead_sym, lead_df = next(
        ((sym, df) for sym, df in symbol_frames.items() if len(df) >= 20),
        (None, None),
    )
    if lead_sym is not None and lead_df is not None:
        decomp_plot = plot_seasonal_decomposition(
            lead_sym,
            lead_df,
            output_path=output_dir / "eda_seasonal_decompose.png",
        )
        logger.info("Saved EDA plots: %s, %s, %s", ret_plot, sq_plot, decomp_plot)
    else:
        logger.warning("Skipping seasonal_decompose plot: no symbol with >= 20 rows.")

    return adf_table


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2-S2 time-series EDA (ADF table, ACF/PACF, seasonal_decompose).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Directory for EDA PNG outputs (default: {DEFAULT_REPORT_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_eda(output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
