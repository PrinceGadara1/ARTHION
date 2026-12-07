"""
src/forecasting/compare_models.py

Step 2.2-S9: Align Always-Up, Persistence, XGBoost, and PriceLSTM predictions on
common (symbol, trade_date) rows for 'test' (2022-2024) and 'holdout' (2025-latest),
evaluate accuracy/CI/precision/recall/MAE/RMSE/per-year breakdown, include the
sentiment era table when preds_xgb_sent_era.csv exists, run a documented Top-10
long-only 1-day-hold trading simulation net of COST_BPS_PER_SIDE * turnover,
and write reports/forecasting/comparison.md + PNG plots.

Run directly:
    python -m src.forecasting.compare_models
    python -m src.forecasting.compare_models --cost-bps 0
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import settings
from src.forecasting.dataset import load_panel
from src.forecasting.metrics import (
    bootstrap_ci,
    directional_accuracy,
    mae,
    rmse,
    sharpe_annualised,
    up_class_metrics,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_REPORT_DIR = settings.PROJECT_ROOT / "reports" / "forecasting"
DEFAULT_INDEX_CSV = settings.PROCESSED_DATA_DIR / "nifty50_index.csv"


def _load_preds_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df


def _build_close_and_persistence(panel: pd.DataFrame | None) -> pd.DataFrame | None:
    """Compute per-(symbol, trade_date) close and causal persistence direction."""
    if panel is None or panel.empty:
        return None
    if isinstance(panel.index, pd.MultiIndex) and {"symbol", "trade_date"}.issubset(
        set(panel.index.names)
    ):
        work = panel.reset_index()[["symbol", "trade_date", "close"]].copy()
    else:
        work = panel[["symbol", "trade_date", "close"]].copy()

    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["close"] = pd.to_numeric(work["close"], errors="coerce").astype(float)
    work = work.sort_values(["symbol", "trade_date"], kind="mergesort").drop_duplicates(
        subset=["symbol", "trade_date"], keep="last"
    )

    prev_close = work.groupby("symbol", sort=False)["close"].shift(1)
    ret_1d = work["close"] / prev_close.replace(0.0, np.nan) - 1.0
    work["persist_prob"] = np.where(ret_1d > 0.0, 1.0, 0.0)
    work["has_prev_close"] = prev_close.notna()
    return work.set_index(["symbol", "trade_date"])[["close", "persist_prob", "has_prev_close"]]


def align_window_predictions(
    xgb_df: pd.DataFrame,
    lstm_df: pd.DataFrame,
    panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Inner-align XGB and LSTM predictions on (symbol, trade_date) and attach
    Always-Up and Persistence baselines + close prices.
    """
    x_work = xgb_df.copy()
    l_work = lstm_df.copy()
    for df in (x_work, l_work):
        df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date

    merged = x_work[["symbol", "trade_date", "prob_up", "pred_ret", "y_up", "y_ret"]].merge(
        l_work[["symbol", "trade_date", "prob_up", "pred_ret"]],
        on=["symbol", "trade_date"],
        how="inner",
        suffixes=("_xgb", "_lstm"),
    )
    merged = merged.rename(
        columns={
            "prob_up_xgb": "xgb_prob",
            "pred_ret_xgb": "xgb_ret",
            "prob_up_lstm": "lstm_prob",
            "pred_ret_lstm": "lstm_ret",
        }
    )
    merged = merged.sort_values(["symbol", "trade_date"], kind="mergesort").reset_index(drop=True)
    merged["year"] = pd.to_datetime(merged["trade_date"]).dt.year.astype(int)
    merged["y_up"] = merged["y_up"].astype(int)
    merged["y_ret"] = merged["y_ret"].astype(float)

    merged["always_up_prob"] = 1.0
    merged["always_up_ret"] = 0.0
    merged["persist_ret"] = 0.0  # random-walk price persistence: E[close_{t+1}] = close_t

    panel_ref = _build_close_and_persistence(panel)
    if panel_ref is not None:
        m_idx = merged.set_index(["symbol", "trade_date"])
        joined = m_idx.join(panel_ref, how="left")
        merged["close"] = joined["close"].to_numpy(dtype=float)
        # Fall back to lagged y_up if any edge row lacked prev_close in panel
        lag_y_up = merged.groupby("symbol", sort=False)["y_up"].shift(1).fillna(0.0).to_numpy(dtype=float)
        has_prev = joined["has_prev_close"].fillna(False).to_numpy(dtype=bool)
        raw_persist = joined["persist_prob"].fillna(0.0).to_numpy(dtype=float)
        merged["persist_prob"] = np.where(has_prev, raw_persist, lag_y_up)
    else:
        merged["close"] = 100.0
        merged["persist_prob"] = (
            merged.groupby("symbol", sort=False)["y_up"].shift(1).fillna(0.0).astype(float)
        )

    return merged


def evaluate_model_table(
    aligned_df: pd.DataFrame,
    model_specs: list[tuple[str, str, str | None]],
) -> pd.DataFrame:
    """
    Compute directional accuracy + 95% date-bootstrap CI, up-class precision/recall,
    price MAE/RMSE, and per-year directional accuracy for each model in *model_specs*.
    """
    dates = aligned_df["trade_date"].to_numpy()
    y_up = aligned_df["y_up"].to_numpy(dtype=int)
    y_ret = aligned_df["y_ret"].to_numpy(dtype=float)
    closes = aligned_df["close"].to_numpy(dtype=float)
    actual_next_close = closes * (1.0 + y_ret)
    years = sorted(aligned_df["year"].unique())

    records: list[dict[str, Any]] = []
    for name, prob_col, ret_col in model_specs:
        probs = aligned_df[prob_col].to_numpy(dtype=float)
        pred_up = (probs >= 0.5).astype(int)
        correct = (y_up == pred_up).astype(float)

        acc, ci_lo, ci_hi = bootstrap_ci(
            dates, correct, n_boot=1000, seed=settings.RANDOM_SEED, by_date=True
        )
        cls = up_class_metrics(y_up, pred_up)

        if ret_col is not None and np.isfinite(closes).all():
            pred_ret = aligned_df[ret_col].to_numpy(dtype=float)
            pred_next_close = closes * (1.0 + pred_ret)
            p_mae = mae(actual_next_close, pred_next_close)
            p_rmse = rmse(actual_next_close, pred_next_close)
        else:
            p_mae = float("nan")
            p_rmse = float("nan")

        row: dict[str, Any] = {
            "model": name,
            "n_rows": len(aligned_df),
            "acc": acc,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "precision": cls["precision"],
            "recall": cls["recall"],
            "price_mae": p_mae,
            "price_rmse": p_rmse,
        }
        for yr in years:
            ymask = aligned_df["year"].to_numpy(dtype=int) == yr
            row[f"acc_{yr}"] = directional_accuracy(y_up[ymask], pred_up[ymask])
        records.append(row)

    return pd.DataFrame(records)


def simulate_top_k_portfolio(
    df: pd.DataFrame,
    prob_col: str,
    *,
    ret_col: str = "y_ret",
    top_k: int = 10,
    cost_bps: float = settings.COST_BPS_PER_SIDE,
) -> pd.DataFrame:
    """
    Long-only equal-weight Top-K daily rebalancing simulation (1-day hold).

    Each trading day t:
      - Select top K = min(top_k, N_t) symbols ranked by prob_col descending
        (tie-broken by symbol ascending) with weight w_{t,i} = 1/K.
      - Gross return: sum_i w_{t,i} * ret_{t,i}.
      - One-way turnover: sum_i |w_{t,i} - w_{t-1,i}| starting from flat w_{-1} = 0.
      - Transaction cost: turnover_t * (cost_bps / 10_000).
      - Net return: gross_ret_t - cost_t.
    """
    if df.empty:
        return pd.DataFrame(columns=["trade_date", "gross_ret", "net_ret", "turnover", "cost"])

    cost_rate = float(cost_bps) / 10_000.0
    prev_weights: dict[str, float] = {}
    daily_rows: list[dict[str, Any]] = []

    work = df[["symbol", "trade_date", prob_col, ret_col]].copy()
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()

    for td, grp in work.groupby("trade_date", sort=True):
        ranked = grp.sort_values([prob_col, "symbol"], ascending=[False, True], kind="mergesort")
        k = min(int(top_k), len(ranked))
        chosen = ranked.iloc[:k]

        w_t: dict[str, float] = {sym: 1.0 / k for sym in chosen["symbol"]}
        gross_ret = float(chosen[ret_col].mean())

        all_syms = set(prev_weights) | set(w_t)
        turnover = sum(abs(w_t.get(s, 0.0) - prev_weights.get(s, 0.0)) for s in all_syms)
        cost = turnover * cost_rate
        net_ret = gross_ret - cost

        daily_rows.append(
            {
                "trade_date": td,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "turnover": turnover,
                "cost": cost,
            }
        )
        prev_weights = w_t

    return pd.DataFrame(daily_rows)


def simulate_equal_weight_benchmark(
    df: pd.DataFrame,
    *,
    ret_col: str = "y_ret",
    cost_bps: float = settings.COST_BPS_PER_SIDE,
) -> pd.DataFrame:
    """Equal-weight universe buy-and-hold benchmark across all symbols on each date."""
    return simulate_top_k_portfolio(
        df.assign(_ew_score=1.0),
        "_ew_score",
        ret_col=ret_col,
        top_k=max(1, int(df["symbol"].nunique()) + 10),
        cost_bps=cost_bps,
    )


def simulate_index_benchmark(
    index_csv: Path,
    dates: list[date],
    *,
    cost_bps: float = settings.COST_BPS_PER_SIDE,
) -> pd.DataFrame:
    """NIFTY 50 buy-and-hold benchmark aligned to *dates* using 1-day forward close return."""
    idx = pd.read_csv(index_csv)
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.date
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce").astype(float)
    idx = idx.sort_values("trade_date", kind="mergesort").drop_duplicates("trade_date", keep="last")
    idx["ret_next"] = idx["close"].shift(-1) / idx["close"] - 1.0
    ret_map = idx.set_index("trade_date")["ret_next"].to_dict()

    cost_rate = float(cost_bps) / 10_000.0
    rows: list[dict[str, Any]] = []
    for i, td in enumerate(sorted(set(dates))):
        raw_r = ret_map.get(td, np.nan)
        gross = float(raw_r) if raw_r is not None and np.isfinite(raw_r) else 0.0
        turnover = 1.0 if i == 0 else 0.0
        cost = turnover * cost_rate
        rows.append(
            {
                "trade_date": td,
                "gross_ret": gross,
                "net_ret": gross - cost,
                "turnover": turnover,
                "cost": cost,
            }
        )
    return pd.DataFrame(rows)


def compute_portfolio_stats(daily_df: pd.DataFrame, label: str) -> dict[str, Any]:
    """Compute annualised gross/net return, Sharpe, max drawdown, and turnover."""
    if daily_df.empty:
        return {
            "strategy": label,
            "n_days": 0,
            "gross_ann_ret": float("nan"),
            "net_ann_ret": float("nan"),
            "gross_sharpe": float("nan"),
            "net_sharpe": float("nan"),
            "gross_max_dd": float("nan"),
            "net_max_dd": float("nan"),
            "mean_turnover": float("nan"),
            "total_cost": 0.0,
        }

    def _ann_ret(rets: np.ndarray) -> float:
        n = len(rets)
        if n == 0:
            return float("nan")
        growth = float(np.prod(1.0 + rets))
        if growth <= 0.0:
            return -1.0
        return float(growth ** (settings.TRADING_DAYS_PER_YEAR / n) - 1.0)

    def _max_dd(rets: np.ndarray) -> float:
        if len(rets) == 0:
            return float("nan")
        eq = np.concatenate(([1.0], np.cumprod(1.0 + rets)))
        peak = np.maximum.accumulate(eq)
        dd = eq / peak - 1.0
        return float(np.min(dd))

    g = daily_df["gross_ret"].to_numpy(dtype=float)
    n = daily_df["net_ret"].to_numpy(dtype=float)
    return {
        "strategy": label,
        "n_days": len(daily_df),
        "gross_ann_ret": _ann_ret(g),
        "net_ann_ret": _ann_ret(n),
        "gross_sharpe": sharpe_annualised(g),
        "net_sharpe": sharpe_annualised(n),
        "gross_max_dd": _max_dd(g),
        "net_max_dd": _max_dd(n),
        "mean_turnover": float(daily_df["turnover"].mean()),
        "total_cost": float(daily_df["cost"].sum()),
    }


def plot_equity_curves(
    window_curves: dict[str, dict[str, pd.DataFrame]],
    output_path: Path,
    *,
    cost_bps: float,
) -> Path:
    """Plot cumulative net equity curves side-by-side for Test and Holdout windows."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_panels = len(window_curves)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5), sharey=False)
    if n_panels == 1:
        axes = [axes]

    colors = {
        "XGB Top-10 (Net)": "#1f77b4",
        "LSTM Top-10 (Net)": "#ff7f0e",
        "EW-50 Buy & Hold": "#2ca02c",
        "NIFTY 50 Buy & Hold": "#7f7f7f",
    }

    for ax, (win_title, curves) in zip(axes, window_curves.items()):
        for label, df in curves.items():
            if df.empty:
                continue
            eq = (1.0 + df["net_ret"].to_numpy(dtype=float)).cumprod()
            dts = pd.to_datetime(df["trade_date"])
            ax.plot(dts, eq, label=label, color=colors.get(label), linewidth=1.8)
        ax.axhline(1.0, color="#cccccc", linestyle="--", linewidth=0.9)
        ax.set_title(f"{win_title} (Cost = {cost_bps:.0f} bps/side)")
        ax.set_ylabel("Cumulative Equity (1.0 = Start)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_accuracy_by_year(
    combined_tables: dict[str, pd.DataFrame],
    output_path: Path,
) -> Path:
    """Plot grouped bar chart of directional accuracy by calendar year across models."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    year_cols: list[str] = []
    model_year_acc: dict[str, dict[str, float]] = {}

    for tbl in combined_tables.values():
        y_cols = [c for c in tbl.columns if c.startswith("acc_")]
        for yc in y_cols:
            if yc not in year_cols:
                year_cols.append(yc)
        for _, row in tbl.iterrows():
            m = row["model"]
            model_year_acc.setdefault(m, {})
            for yc in y_cols:
                model_year_acc[m][yc] = float(row[yc])

    year_cols = sorted(year_cols)
    years_lbl = [c.replace("acc_", "") for c in year_cols]
    models = list(model_year_acc.keys())

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(years_lbl), dtype=float)
    width = 0.8 / max(1, len(models))

    for i, m in enumerate(models):
        vals = [model_year_acc[m].get(yc, np.nan) * 100.0 for yc in year_cols]
        offset = (i - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=m)

    ax.axhline(50.0, color="#d62728", linestyle="--", linewidth=1.1, label="50.0% Coin Flip")
    ax.set_xticks(x)
    ax.set_xticklabels(years_lbl)
    ax.set_ylabel("Directional Accuracy (%)")
    ax.set_title("Directional Accuracy by Calendar Year (Common Aligned Rows)")
    ax.set_ylim(35.0, 65.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_findings(
    metrics_by_window: dict[str, pd.DataFrame],
    sim_by_window: dict[str, pd.DataFrame],
    era_stats: dict[str, Any] | None,
    *,
    cost_bps: float,
) -> list[str]:
    """Generate data-driven bullet points strictly from observed metrics (no hard-coded claims)."""
    bullets: list[str] = []

    for win_label, m_df in metrics_by_window.items():
        always_up_row = m_df.loc[m_df["model"] == "Always-Up"].iloc[0]
        always_up_acc = float(always_up_row["acc"])
        for model_name in ("XGBoost", "PriceLSTM", "Persistence"):
            sub = m_df.loc[m_df["model"] == model_name]
            if sub.empty:
                continue
            r = sub.iloc[0]
            acc = float(r["acc"])
            lo = float(r["ci_low"])
            hi = float(r["ci_high"])
            if lo <= 0.50 <= hi:
                ci_note = "95% CI includes 0.50: not distinguishable from coin-flip chance"
            elif lo > 0.50:
                ci_note = "95% CI lies strictly above 0.50"
            else:
                ci_note = "95% CI lies strictly below 0.50"
            edge_au = acc - always_up_acc
            bullets.append(
                f"**{win_label} — {model_name}**: {acc:.2%} [{lo:.2%}, {hi:.2%}] "
                f"({ci_note}; {edge_au:+.2%} vs Always-Up {always_up_acc:.2%})."
            )

    if "Test (2022-2024)" in metrics_by_window and "Holdout (2025-latest)" in metrics_by_window:
        t_df = metrics_by_window["Test (2022-2024)"].set_index("model")
        h_df = metrics_by_window["Holdout (2025-latest)"].set_index("model")
        for m in ("XGBoost", "PriceLSTM"):
            if m in t_df.index and m in h_df.index:
                delta = float(h_df.loc[m, "acc"]) - float(t_df.loc[m, "acc"])
                bullets.append(
                    f"**Regime shift ({m})**: Test {float(t_df.loc[m, 'acc']):.2%} -> "
                    f"Holdout {float(h_df.loc[m, 'acc']):.2%} ({delta:+.2%})."
                )

    for win_label, s_df in sim_by_window.items():
        s_idx = s_df.set_index("strategy")
        ew_net = float(s_idx.loc["EW-50 Buy & Hold", "net_ann_ret"])
        nifty_net = float(s_idx.loc["NIFTY 50 Buy & Hold", "net_ann_ret"])
        for strat in ("XGB Top-10 (Net)", "LSTM Top-10 (Net)"):
            if strat not in s_idx.index:
                continue
            row = s_idx.loc[strat]
            gross_r = float(row["gross_ann_ret"])
            net_r = float(row["net_ann_ret"])
            drag = gross_r - net_r
            vs_ew = net_r - ew_net
            vs_nif = net_r - nifty_net
            bullets.append(
                f"**{win_label} — {strat}**: gross {gross_r:.2%} -> net {net_r:.2%} "
                f"(cost drag {drag:.2%}/yr at {cost_bps:.0f} bps/side; "
                f"{vs_ew:+.2%} vs EW-50 {ew_net:.2%}, {vs_nif:+.2%} vs NIFTY {nifty_net:.2%}; "
                f"Net Sharpe {float(row['net_sharpe']):.2f}, MaxDD {float(row['net_max_dd']):.2%})."
            )

    if era_stats is not None:
        lo, hi = era_stats["diff_ci"]
        sig_txt = (
            "paired CI includes 0.00 (no statistically distinguishable lift over price-only)"
            if lo <= 0.0 <= hi
            else "paired CI excludes 0.00"
        )
        bullets.append(
            f"**Sentiment Era ({era_stats['n_days']} trading days, `has_news==1` n={era_stats['n_news']})**: "
            f"XGB Price-Only {era_stats['acc_a']:.2%} vs XGB+Sentiment {era_stats['acc_b']:.2%} "
            f"(A-B = {era_stats['diff_ab']:+.2%} [{lo:+.2%}, {hi:+.2%}]; {sig_txt})."
        )
    else:
        bullets.append(
            "**Sentiment Era**: `preds_xgb_sent_era.csv` was not found; run `python -m src.forecasting.run_multisignal` to include era-only sentiment results."
        )

    return bullets


def _format_accuracy_table(df: pd.DataFrame) -> list[str]:
    year_cols = sorted([c for c in df.columns if c.startswith("acc_")])
    year_hdr = " | ".join(c.replace("acc_", "") for c in year_cols)
    year_sep = " | ".join("---:" for _ in year_cols)
    lines = [
        f"| Model | N | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | {year_hdr} |",
        f"|---|---:|---|---:|---:|---:|---:|{year_sep}|",
    ]
    for _, r in df.iterrows():
        mae_s = f"{r['price_mae']:.2f}" if np.isfinite(r["price_mae"]) else "—"
        rmse_s = f"{r['price_rmse']:.2f}" if np.isfinite(r["price_rmse"]) else "—"
        yr_vals = " | ".join(f"{float(r[c]):.2%}" for c in year_cols)
        lines.append(
            f"| {r['model']} | {int(r['n_rows'])} | "
            f"{float(r['acc']):.2%} [{float(r['ci_low']):.2%}, {float(r['ci_high']):.2%}] | "
            f"{float(r['precision']):.2%} | {float(r['recall']):.2%} | "
            f"{mae_s} | {rmse_s} | {yr_vals} |"
        )
    return lines


def _format_sim_table(df: pd.DataFrame) -> list[str]:
    lines = [
        "| Strategy | Days | Gross Ann Ret | Net Ann Ret | Gross Sharpe | Net Sharpe | Net Max DD | Mean Daily Turnover |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['strategy']} | {int(r['n_days'])} | "
            f"{float(r['gross_ann_ret']):.2%} | {float(r['net_ann_ret']):.2%} | "
            f"{float(r['gross_sharpe']):.2f} | {float(r['net_sharpe']):.2f} | "
            f"{float(r['net_max_dd']):.2%} | {float(r['mean_turnover']):.2%} |"
        )
    return lines


def run_comparison(
    *,
    output_dir: Path = DEFAULT_REPORT_DIR,
    index_csv: Path = DEFAULT_INDEX_CSV,
    cost_bps: float = settings.COST_BPS_PER_SIDE,
    top_k: int = 10,
    panel: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run full comparison over test, holdout, and optional sentiment era predictions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if panel is None:
        panel = load_panel()

    window_files = {
        "Test (2022-2024)": (
            output_dir / "preds_xgb_test.csv",
            output_dir / "preds_lstm_test.csv",
        ),
        "Holdout (2025-latest)": (
            output_dir / "preds_xgb_holdout.csv",
            output_dir / "preds_lstm_holdout.csv",
        ),
    }

    model_specs = [
        ("Always-Up", "always_up_prob", None),
        ("Persistence", "persist_prob", "persist_ret"),
        ("XGBoost", "xgb_prob", "xgb_ret"),
        ("PriceLSTM", "lstm_prob", "lstm_ret"),
    ]

    metrics_by_window: dict[str, pd.DataFrame] = {}
    sim_by_window: dict[str, pd.DataFrame] = {}
    curves_by_window: dict[str, dict[str, pd.DataFrame]] = {}

    for win_label, (xgb_path, lstm_path) in window_files.items():
        if not xgb_path.exists() or not lstm_path.exists():
            raise FileNotFoundError(
                f"Missing prediction files for {win_label}: {xgb_path} / {lstm_path}"
            )
        xgb_df = _load_preds_csv(xgb_path)
        lstm_df = _load_preds_csv(lstm_path)
        aligned = align_window_predictions(xgb_df, lstm_df, panel=panel)

        metrics_by_window[win_label] = evaluate_model_table(aligned, model_specs)

        xgb_daily = simulate_top_k_portfolio(aligned, "xgb_prob", top_k=top_k, cost_bps=cost_bps)
        lstm_daily = simulate_top_k_portfolio(aligned, "lstm_prob", top_k=top_k, cost_bps=cost_bps)
        ew_daily = simulate_equal_weight_benchmark(aligned, cost_bps=cost_bps)
        idx_daily = simulate_index_benchmark(
            index_csv,
            sorted(aligned["trade_date"].unique()),
            cost_bps=cost_bps,
        )

        curves_by_window[win_label] = {
            "XGB Top-10 (Net)": xgb_daily,
            "LSTM Top-10 (Net)": lstm_daily,
            "EW-50 Buy & Hold": ew_daily,
            "NIFTY 50 Buy & Hold": idx_daily,
        }
        sim_by_window[win_label] = pd.DataFrame(
            [
                compute_portfolio_stats(xgb_daily, "XGB Top-10 (Net)"),
                compute_portfolio_stats(lstm_daily, "LSTM Top-10 (Net)"),
                compute_portfolio_stats(ew_daily, "EW-50 Buy & Hold"),
                compute_portfolio_stats(idx_daily, "NIFTY 50 Buy & Hold"),
            ]
        )

    # Optional sentiment era comparison table
    era_path = output_dir / "preds_xgb_sent_era.csv"
    era_table: pd.DataFrame | None = None
    era_stats: dict[str, Any] | None = None
    if era_path.exists():
        era_raw = _load_preds_csv(era_path)
        era_dates = era_raw["trade_date"].to_numpy()
        y_up_e = era_raw["y_up"].to_numpy(dtype=int)
        corr_a = (y_up_e == (era_raw["prob_up_a"].to_numpy(dtype=float) >= 0.5)).astype(float)
        corr_b = (y_up_e == (era_raw["prob_up_b"].to_numpy(dtype=float) >= 0.5)).astype(float)
        acc_a, lo_a, hi_a = bootstrap_ci(era_dates, corr_a, seed=settings.RANDOM_SEED, by_date=True)
        acc_b, lo_b, hi_b = bootstrap_ci(era_dates, corr_b, seed=settings.RANDOM_SEED, by_date=True)
        diff_ab, diff_lo, diff_hi = bootstrap_ci(
            era_dates, corr_a - corr_b, seed=settings.RANDOM_SEED, by_date=True
        )
        news_mask = era_raw["has_news"].to_numpy(dtype=int) == 1
        n_news = int(news_mask.sum())
        acc_a_news = directional_accuracy(y_up_e[news_mask], era_raw["prob_up_a"].to_numpy()[news_mask] >= 0.5) if n_news else float("nan")
        acc_b_news = directional_accuracy(y_up_e[news_mask], era_raw["prob_up_b"].to_numpy()[news_mask] >= 0.5) if n_news else float("nan")

        era_table = pd.DataFrame(
            [
                {
                    "model": "XGB Price-Only (A)",
                    "n_rows": len(era_raw),
                    "acc": acc_a,
                    "ci_low": lo_a,
                    "ci_high": hi_a,
                    "news_acc": acc_a_news,
                },
                {
                    "model": "XGB + Sentiment (B)",
                    "n_rows": len(era_raw),
                    "acc": acc_b,
                    "ci_low": lo_b,
                    "ci_high": hi_b,
                    "news_acc": acc_b_news,
                },
            ]
        )
        era_stats = {
            "n_days": int(era_raw["trade_date"].nunique()),
            "n_news": n_news,
            "acc_a": acc_a,
            "acc_b": acc_b,
            "diff_ab": diff_ab,
            "diff_ci": (diff_lo, diff_hi),
        }

    eq_png = plot_equity_curves(
        curves_by_window,
        output_dir / "comparison_equity_curves.png",
        cost_bps=cost_bps,
    )
    yr_png = plot_accuracy_by_year(
        metrics_by_window,
        output_dir / "comparison_accuracy_by_year.png",
    )

    findings = generate_findings(metrics_by_window, sim_by_window, era_stats, cost_bps=cost_bps)

    lines: list[str] = [
        "# Step 2.2-S9: Model Comparison & Trading Simulation Report",
        "",
        "## Auto-Generated Findings",
    ]
    lines.extend([f"- {b}" for b in findings])
    lines.extend(
        [
            "",
            "## Trading Simulation Assumptions",
            f"- **Rule**: Each trading day rank stocks by `prob_up` descending, go long top-{top_k} equal-weight (`1/{top_k}` each), hold 1 trading day.",
            f"- **Cost model**: `COST_BPS_PER_SIDE = {cost_bps:.1f}` bps (`{cost_bps / 10_000.0:.5f}` per unit weight traded), applied to daily one-way turnover `sum_i |w_{{t,i}} - w_{{t-1,i}}|` starting from flat cash.",
            f"- **Benchmarks**: Equal-weight universe buy-and-hold and `{index_csv.name}` buy-and-hold over the exact same aligned dates.",
            "",
        ]
    )

    for win_label in ("Test (2022-2024)", "Holdout (2025-latest)"):
        lines.append(f"## {win_label} — Aligned Forecast Metrics")
        lines.extend(_format_accuracy_table(metrics_by_window[win_label]))
        lines.append("")
        lines.append(f"## {win_label} — Top-{top_k} Trading Simulation")
        lines.extend(_format_sim_table(sim_by_window[win_label]))
        lines.append("")

    lines.append("## Sentiment Era Comparison (`preds_xgb_sent_era.csv`)")
    if era_table is not None and era_stats is not None:
        lines.append(
            f"- **Era**: {era_stats['n_days']} trading days, `has_news == 1` rows: `n={era_stats['n_news']}`"
        )
        lines.append(
            f"- **Paired Difference (A - B)**: {era_stats['diff_ab']:+.2%} "
            f"[{era_stats['diff_ci'][0]:+.2%}, {era_stats['diff_ci'][1]:+.2%}]"
        )
        lines.append("")
        lines.append("| Model | N | Era Accuracy (95% CI) | `has_news == 1` Accuracy |")
        lines.append("|---|---:|---|---:|")
        for _, r in era_table.iterrows():
            na_s = f"{float(r['news_acc']):.2%}" if np.isfinite(r["news_acc"]) else "n/a"
            lines.append(
                f"| {r['model']} | {int(r['n_rows'])} | "
                f"{float(r['acc']):.2%} [{float(r['ci_low']):.2%}, {float(r['ci_high']):.2%}] | {na_s} |"
            )
    else:
        lines.append("- `preds_xgb_sent_era.csv` not present in `reports/forecasting/`; run `python -m src.forecasting.run_multisignal` to populate.")

    lines.extend(
        [
            "",
            "## Visualisations",
            f"![Equity Curves]({eq_png.name})",
            "",
            f"![Accuracy by Calendar Year]({yr_png.name})",
        ]
    )

    md_path = output_dir / "comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote comparison report to %s (plots: %s, %s)", md_path, eq_png.name, yr_png.name)

    return {
        "md_path": md_path,
        "equity_png": eq_png,
        "accuracy_png": yr_png,
        "metrics_by_window": metrics_by_window,
        "sim_by_window": sim_by_window,
        "era_stats": era_stats,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.2-S9: Compare aligned models and run Top-10 trading simulation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"Directory containing preds_*.csv and receiving outputs (default: {DEFAULT_REPORT_DIR}).",
    )
    parser.add_argument(
        "--index-csv",
        type=Path,
        default=DEFAULT_INDEX_CSV,
        help=f"NIFTY 50 index CSV path (default: {DEFAULT_INDEX_CSV}).",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=settings.COST_BPS_PER_SIDE,
        help=f"Transaction cost in bps per side (default: {settings.COST_BPS_PER_SIDE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top stocks to hold equal-weight each day (default: 10).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_comparison(
        output_dir=args.output_dir,
        index_csv=args.index_csv,
        cost_bps=args.cost_bps,
        top_k=args.top_k,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
