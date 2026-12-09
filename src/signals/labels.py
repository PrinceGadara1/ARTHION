"""
src/signals/labels.py

Step 2.3-S3: Forward-horizon Buy/Sell/Hold label construction.
This is the ONLY module in Step 2.3 permitted to call shift(-h).

Classes:
  0 = SELL  (fwd_ret < -thr)
  1 = HOLD  (-thr <= fwd_ret <= +thr, including exact boundaries)
  2 = BUY   (fwd_ret > +thr)

Rows with a >20% |daily return| inside their forward window are KEPT (mostly
real events; dropping them would flatter evaluation) and counted in the report.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.features import MAX_ABS_DAILY_RETURN, _ensure_panel_columns
from src.utils.logger import get_logger

logger = get_logger(__name__)

LABEL_COLUMNS = ["fwd_ret_5d", "label_end_date", "signal_class"]
CLASS_NAMES = {0: "SELL", 1: "HOLD", 2: "BUY"}
DEFAULT_LABEL_REPORT = settings.PROJECT_ROOT / "reports" / "signals" / "label_distribution.md"
_BOUNDARY_EPS = 1e-12


def make_signal_labels(
    panel: pd.DataFrame,
    horizon: int = settings.SIGNAL_HORIZON_DAYS,
    thr: float = settings.SIGNAL_THRESHOLD,
) -> pd.DataFrame:
    """
    Build forward `horizon`-trading-day return labels per symbol.
    Returns DataFrame indexed by (symbol, trade_date) with columns:
      - fwd_ret_5d
      - label_end_date (trade_date of close at t + horizon)
      - signal_class (0=SELL, 1=HOLD, 2=BUY)

    The last `horizon` rows per symbol have no full forward window and are dropped.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if thr < 0:
        raise ValueError(f"thr must be >= 0, got {thr}")

    empty_idx = pd.MultiIndex.from_arrays([[], []], names=["symbol", "trade_date"])
    df = _ensure_panel_columns(panel)
    if df.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS, index=empty_idx)

    parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        close = grp["close"]
        future_close = close.shift(-horizon)
        end_dates = grp["trade_date"].shift(-horizon)

        valid_mask = (close > 0.0) & pd.notna(future_close) & pd.notna(end_dates)
        fwd_ret = np.where(valid_mask, (future_close - close) / close, np.nan)

        signal_class = np.where(
            pd.isna(fwd_ret),
            np.nan,
            np.where(
                fwd_ret > (thr + _BOUNDARY_EPS),
                2,
                np.where(fwd_ret < (-thr - _BOUNDARY_EPS), 0, 1),
            ),
        )

        sym_labels = pd.DataFrame(
            {
                "symbol": grp["symbol"],
                "trade_date": grp["trade_date"],
                "fwd_ret_5d": fwd_ret,
                "label_end_date": end_dates,
                "signal_class": signal_class,
            }
        )
        sym_labels = sym_labels.dropna(subset=["fwd_ret_5d", "label_end_date", "signal_class"]).copy()
        sym_labels["signal_class"] = sym_labels["signal_class"].astype(int)
        parts.append(sym_labels)

    if not parts:
        return pd.DataFrame(columns=LABEL_COLUMNS, index=empty_idx)

    out = pd.concat(parts, ignore_index=True)
    out = out.set_index(["symbol", "trade_date"])[LABEL_COLUMNS].sort_index()
    logger.info(
        "make_signal_labels: horizon=%d thr=%.4f | labeled_rows=%d | counts=%s",
        horizon,
        thr,
        len(out),
        out["signal_class"].value_counts().sort_index().to_dict(),
    )
    return out


def count_jump_windows(
    panel: pd.DataFrame,
    labels_df: pd.DataFrame,
    horizon: int = settings.SIGNAL_HORIZON_DAYS,
    max_abs_daily_ret: float = MAX_ABS_DAILY_RETURN,
) -> int:
    """
    Count labeled rows whose forward (t+1 .. t+horizon) window contains at least
    one daily return with |ret| > max_abs_daily_ret. These rows are kept in labels_df.
    """
    if panel is None or panel.empty or labels_df is None or labels_df.empty:
        return 0

    df = _ensure_panel_columns(panel)
    jump_parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        daily_ret = grp["close"] / grp["close"].shift(1).replace(0.0, np.nan) - 1.0
        is_jump = (daily_ret.abs() > max_abs_daily_ret).fillna(False)

        in_window = pd.Series(False, index=grp.index)
        for k in range(1, horizon + 1):
            in_window = in_window | is_jump.shift(-k, fill_value=False)

        jump_parts.append(
            pd.DataFrame(
                {
                    "symbol": grp["symbol"],
                    "trade_date": grp["trade_date"],
                    "has_jump_window": in_window,
                }
            )
        )

    jump_df = pd.concat(jump_parts, ignore_index=True).set_index(["symbol", "trade_date"])
    aligned = jump_df.reindex(labels_df.index)["has_jump_window"].fillna(False)
    return int(aligned.sum())


def render_label_distribution_markdown(
    labels_df: pd.DataFrame,
    n_jump_windows: int,
    horizon: int = settings.SIGNAL_HORIZON_DAYS,
    thr: float = settings.SIGNAL_THRESHOLD,
) -> str:
    """Render class shares overall and per year to Markdown."""
    total = len(labels_df)
    counts = labels_df["signal_class"].value_counts().to_dict() if total > 0 else {}
    sell_n = int(counts.get(0, 0))
    hold_n = int(counts.get(1, 0))
    buy_n = int(counts.get(2, 0))

    def _pct(n: int, denom: int) -> str:
        return f"{(100.0 * n / denom):.2f}%" if denom > 0 else "0.00%"

    lines: list[str] = [
        "# Step 2.3-S3: Signal Label Distribution",
        "",
        f"- **Horizon (`SIGNAL_HORIZON_DAYS`)**: {horizon} trading days",
        f"- **Threshold (`SIGNAL_THRESHOLD`)**: +/-{thr * 100:.2f}% (boundaries `+/-{thr * 100:.2f}%` are HOLD)",
        f"- **Total labeled rows**: {total}",
        f"- **Windows with `|daily ret| > {MAX_ABS_DAILY_RETURN * 100:.0f}%` (kept)**: {n_jump_windows} ({_pct(n_jump_windows, total)})",
        "",
        "## Overall Class Balance",
        "",
        "| Class | Code | Count | Share |",
        "|---|---:|---:|---:|",
        f"| SELL | 0 | {sell_n} | {_pct(sell_n, total)} |",
        f"| HOLD | 1 | {hold_n} | {_pct(hold_n, total)} |",
        f"| BUY | 2 | {buy_n} | {_pct(buy_n, total)} |",
        "",
        "## Class Share per Year",
        "",
        "| Year | Total | SELL (0) | HOLD (1) | BUY (2) | SELL % | HOLD % | BUY % |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if total == 0:
        lines.append("| (none) | 0 | 0 | 0 | 0 | 0.00% | 0.00% | 0.00% |")
    else:
        tmp = labels_df.reset_index().copy()
        tmp["year"] = pd.to_datetime(tmp["trade_date"]).dt.year
        grouped = (
            tmp.groupby(["year", "signal_class"])
            .size()
            .unstack(fill_value=0)
            .sort_index()
        )
        for year, row in grouped.iterrows():
            s = int(row.get(0, 0))
            h = int(row.get(1, 0))
            b = int(row.get(2, 0))
            tot_y = s + h + b
            lines.append(
                f"| {int(year)} | {tot_y} | {s} | {h} | {b} | "
                f"{_pct(s, tot_y)} | {_pct(h, tot_y)} | {_pct(b, tot_y)} |"
            )

    return "\n".join(lines) + "\n"


def run_label_report(output_path: Path = DEFAULT_LABEL_REPORT) -> Path:
    """Load DB panel, build labels, count jump windows, and write label_distribution.md."""
    from src.forecasting.dataset import load_panel

    panel = load_panel()
    labels_df = make_signal_labels(panel)
    n_jumps = count_jump_windows(panel, labels_df)
    report_md = render_label_distribution_markdown(labels_df, n_jump_windows=n_jumps)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_md, encoding="utf-8")
    logger.info("Wrote label distribution report to %s (jump_windows=%d)", out, n_jumps)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.signals.labels",
        description="Build 5-day signal labels and write label_distribution.md.",
    )
    parser.parse_args(argv)
    run_label_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
