"""
src/signals/risk.py

Step 2.3-S7: Composite stock risk score (0-100) and Low/Medium/High rating
from 30d realised volatility, 252d market beta, 252d max drawdown, and
30d negative-sentiment frequency. Pure numpy/pandas (no statsmodels).
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from config import settings
from src.forecasting.dataset import load_index, load_panel, strip_ticker_suffix
from src.forecasting.features import MAX_ABS_DAILY_RETURN
from src.forecasting.sentiment_features import load_daily_sentiment
from src.utils.calendar import is_nse_trading_day
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT_PATH = _PROJECT_ROOT / "reports" / "signals" / "risk_snapshot.md"
TECH_COMPONENTS = ("vol", "beta", "mdd")
OUTPUT_COLUMNS = [
    "symbol",
    "risk_score",
    "risk_rating",
    "vol",
    "beta",
    "mdd",
    "neg_sent_freq",
    "components_used",
]


def _to_date(val: str | date | datetime | pd.Timestamp) -> date:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return pd.Timestamp(val).date()


def realised_vol_30d(close: Sequence[float] | pd.Series | np.ndarray) -> float:
    """
    Annualised 30-trading-day realised volatility:
    std of daily simple returns (ddof=1) over the trailing 30 returns * sqrt(TRADING_DAYS_PER_YEAR).
    """
    s = pd.Series(close, dtype=float).dropna()
    if len(s) < 2:
        return float("nan")

    rets = s.pct_change().dropna()
    rets = rets.replace([np.inf, -np.inf], np.nan).dropna()
    if len(rets) > 30:
        rets = rets.iloc[-30:]
    if len(rets) < 2:
        return float("nan")

    return float(rets.std(ddof=1) * np.sqrt(settings.TRADING_DAYS_PER_YEAR))


def beta_252d(
    stock_ret: Sequence[float] | pd.Series | np.ndarray,
    index_ret: Sequence[float] | pd.Series | np.ndarray,
) -> float:
    """
    Market beta over up to the trailing 252 aligned trading dates:
        cov(stock_ret, index_ret) / var(index_ret)
    """
    if isinstance(stock_ret, pd.Series) and isinstance(index_ret, pd.Series):
        aligned = pd.concat({"stock": stock_ret, "index": index_ret}, axis=1).dropna()
        if len(aligned) > 252:
            aligned = aligned.iloc[-252:]
        s_vals = aligned["stock"].to_numpy(dtype=float)
        i_vals = aligned["index"].to_numpy(dtype=float)
    else:
        s_arr = np.asarray(stock_ret, dtype=float)
        i_arr = np.asarray(index_ret, dtype=float)
        if len(s_arr) != len(i_arr):
            raise ValueError(f"Length mismatch: stock_ret={len(s_arr)} != index_ret={len(i_arr)}")
        valid = np.isfinite(s_arr) & np.isfinite(i_arr)
        s_vals = s_arr[valid][-252:]
        i_vals = i_arr[valid][-252:]

    if len(s_vals) < 2:
        return float("nan")

    var_idx = float(np.var(i_vals, ddof=1))
    if not np.isfinite(var_idx) or var_idx <= 0.0:
        return float("nan")

    cov_si = float(np.cov(s_vals, i_vals, ddof=1)[0, 1])
    return float(cov_si / var_idx)


def max_drawdown_252d(close: Sequence[float] | pd.Series | np.ndarray) -> float:
    """
    Worst peak-to-trough drawdown over the last 252 trading days as a positive fraction.
    """
    s = pd.Series(close, dtype=float).dropna()
    if s.empty:
        return float("nan")

    window = s.iloc[-252:]
    if (window <= 0.0).any():
        return float("nan")

    running_max = window.cummax()
    drawdowns = (running_max - window) / running_max
    return float(drawdowns.max())


def neg_sentiment_freq_30d(
    sent_df: pd.DataFrame | None,
    symbol: str,
    as_of: str | date | datetime | pd.Timestamp,
) -> float:
    """
    Share of news days with `finbert_score < NEG_SENT_THRESHOLD` in the last
    30 calendar days up to `as_of` (inclusive). Returns NaN if fewer than 5 news days.
    """
    if sent_df is None or sent_df.empty:
        return float("nan")

    as_of_d = _to_date(as_of)
    window_start = as_of_d - timedelta(days=30)
    sym_norm = strip_ticker_suffix(symbol)

    df = sent_df.copy()
    df["symbol"] = df["symbol"].astype(str).map(strip_ticker_suffix)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["finbert_score"] = pd.to_numeric(df["finbert_score"], errors="coerce")

    mask = (
        (df["symbol"] == sym_norm)
        & (df["trade_date"] >= window_start)
        & (df["trade_date"] <= as_of_d)
        & df["finbert_score"].notna()
    )
    if "n_articles" in df.columns:
        n_art = pd.to_numeric(df["n_articles"], errors="coerce")
        mask &= n_art.isna() | (n_art > 0)

    sub = df.loc[mask].sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
    if len(sub) < 5:
        return float("nan")

    return float((sub["finbert_score"] < settings.NEG_SENT_THRESHOLD).mean())


def normalise(value: float, lo: float, hi: float) -> float:
    """Linearly scale `value` from `[lo, hi]` into `[0.0, 100.0]` clipped."""
    if hi <= lo:
        raise ValueError(f"Invalid band: hi ({hi}) must be > lo ({lo})")
    if value is None or not np.isfinite(float(value)):
        return float("nan")
    scaled = 100.0 * (float(value) - float(lo)) / (float(hi) - float(lo))
    return float(np.clip(scaled, 0.0, 100.0))


def renormalise_weights(
    available_keys: Iterable[str],
    weights: Mapping[str, float] = settings.RISK_WEIGHTS,
) -> dict[str, float]:
    """Renormalise `weights` over `available_keys` so the active weights sum to 1.0."""
    avail = [k for k in weights if k in set(available_keys)]
    total = sum(float(weights[k]) for k in avail)
    if total <= 0.0:
        raise ValueError(f"No positive weights for available_keys={list(available_keys)}")
    return {k: float(weights[k]) / total for k in avail}


def risk_rating_from_score(
    score: float,
    cuts: tuple[int, int] = settings.RISK_RATING_CUTS,
) -> str:
    """Map numeric risk score to 'Low' (<33), 'Medium' (33-66), 'High' (>66), or 'Unknown'."""
    if score is None or not np.isfinite(float(score)):
        return "Unknown"
    low_cut, high_cut = cuts
    if float(score) < low_cut:
        return "Low"
    if float(score) <= high_cut:
        return "Medium"
    return "High"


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


def _has_suspect_daily_return(
    stock_ret: pd.Series,
    index_ret: pd.Series,
    max_abs_ret: float = MAX_ABS_DAILY_RETURN,
) -> bool:
    """
    Return True if any |daily return| > `max_abs_ret` falls in the 30d vol window
    or the 252d aligned beta window.
    """
    if stock_ret.empty:
        return False

    vol_window = stock_ret.iloc[-30:]
    if (vol_window.abs() > max_abs_ret).any():
        return True

    if not index_ret.empty:
        aligned = pd.concat({"stock": stock_ret, "index": index_ret}, axis=1).dropna()
        beta_window = aligned["stock"].iloc[-252:]
    else:
        beta_window = stock_ret.iloc[-252:]

    return bool((beta_window.abs() > max_abs_ret).any())


def risk_scores_for_date(
    ds: str | date,
    panel: pd.DataFrame,
    index_df: pd.DataFrame,
    sentiment_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute composite risk scores and ratings for all symbols in `panel` as-of `ds`.
    Rejects non-trading days, uses only data <= `ds`, renormalises weights across
    available components, and returns NaN + 'Unknown' if fewer than 3 technical
    components or fewer than `RISK_MIN_HISTORY_DAYS` trading days exist.
    """
    ds_d = _to_date(ds)
    ds_str = ds_d.isoformat()
    if not is_nse_trading_day(ds_str):
        raise ValueError(
            f"Refusing to score non-trading day {ds_str} (weekend or NSE holiday)."
        )

    if panel is None or panel.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    panel_upto = _filter_upto_date(panel, ds_d)
    index_upto = _filter_upto_date(index_df, ds_d)
    sent_upto = _filter_upto_date(sentiment_df, ds_d)

    if panel_upto is None or panel_upto.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    idx_clean = (
        index_upto.sort_values("trade_date", kind="mergesort")
        .drop_duplicates(subset=["trade_date"], keep="last")
        .copy()
    )
    idx_clean["trade_date"] = pd.to_datetime(idx_clean["trade_date"]).dt.date
    idx_series = idx_clean.set_index("trade_date")["close"].astype(float)
    index_ret = idx_series.pct_change().dropna()

    symbols = sorted(panel_upto.index.get_level_values("symbol").unique())
    rows: list[dict[str, object]] = []

    for sym in symbols:
        sym_df = panel_upto.loc[sym].copy()
        sym_dates = pd.to_datetime(sym_df.index).date
        close_s = pd.Series(sym_df["close"].to_numpy(dtype=float), index=sym_dates).sort_index()
        close_s = close_s[~close_s.index.duplicated(keep="last")].dropna()

        n_days = len(close_s)
        stock_ret = close_s.pct_change().dropna()
        suspect_data = _has_suspect_daily_return(stock_ret, index_ret)

        vol = realised_vol_30d(close_s)
        beta = beta_252d(stock_ret, index_ret)
        mdd = max_drawdown_252d(close_s)
        neg_sent = neg_sentiment_freq_30d(sent_upto, sym, ds_d)

        raw_components = {
            "vol": vol,
            "beta": beta,
            "mdd": mdd,
            "neg_sent": neg_sent,
        }
        norm_components = {
            k: normalise(v, *settings.RISK_BANDS[k])
            for k, v in raw_components.items()
            if k in settings.RISK_BANDS and np.isfinite(v)
        }
        tech_avail = sum(1 for k in TECH_COMPONENTS if k in norm_components)

        if suspect_data:
            logger.warning(
                "risk_scores_for_date(%s): %s flagged as suspect_data (|daily ret| > %.2f%% in 30d/252d window)",
                ds_str,
                sym,
                MAX_ABS_DAILY_RETURN * 100.0,
            )
            risk_score = float("nan")
            risk_rating = "Unknown"
            used_str = "suspect_data"
        elif n_days < settings.RISK_MIN_HISTORY_DAYS or tech_avail < 3:
            risk_score = float("nan")
            risk_rating = "Unknown"
            used_str = ""
        else:
            active_weights = renormalise_weights(norm_components.keys(), settings.RISK_WEIGHTS)
            risk_score = float(sum(active_weights[k] * norm_components[k] for k in active_weights))
            risk_rating = risk_rating_from_score(risk_score, settings.RISK_RATING_CUTS)
            used_str = ",".join(active_weights.keys())

        rows.append(
            {
                "symbol": sym,
                "risk_score": risk_score,
                "risk_rating": risk_rating,
                "vol": vol,
                "beta": beta,
                "mdd": mdd,
                "neg_sent_freq": neg_sent,
                "components_used": used_str,
            }
        )

    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    logger.info(
        "risk_scores_for_date(%s): scored=%d unknown=%d",
        ds_str,
        int((out["risk_rating"] != "Unknown").sum()),
        int((out["risk_rating"] == "Unknown").sum()),
    )
    return out


def _fmt_float(val: float, decimals: int = 3, pct: bool = False) -> str:
    if val is None or not np.isfinite(float(val)):
        return "n/a"
    if pct:
        return f"{float(val) * 100:.{decimals}f}%"
    return f"{float(val):.{decimals}f}"


def _format_snapshot_markdown(ds: str, df: pd.DataFrame) -> str:
    """Render `reports/signals/risk_snapshot.md`."""
    counts = df["risk_rating"].value_counts().to_dict()
    scored = df.loc[df["risk_score"].notna()].sort_values("risk_score", ascending=False)
    unknown = df.loc[df["risk_score"].isna()].sort_values("symbol")
    ordered = pd.concat([scored, unknown], ignore_index=True)

    top5 = scored.head(5)
    bot5 = scored.tail(5).sort_values("risk_score", ascending=True)

    lines: list[str] = [
        f"# Step 2.3-S7: Composite Risk Snapshot ({ds})",
        "",
        f"- **As-of date**: `{ds}`",
        f"- **Weights**: `{settings.RISK_WEIGHTS}` (renormalised over available components)",
        f"- **Bands**: `{settings.RISK_BANDS}`",
        f"- **Rating cuts**: Low `< {settings.RISK_RATING_CUTS[0]}`, Medium `{settings.RISK_RATING_CUTS[0]}–{settings.RISK_RATING_CUTS[1]}`, High `> {settings.RISK_RATING_CUTS[1]}`, Unknown if `< {settings.RISK_MIN_HISTORY_DAYS}` trading days or `< 3` technical components",
        "",
        "## Rating Counts",
        "",
        "| Rating | Count |",
        "|---|---:|",
    ]
    for rating in ("High", "Medium", "Low", "Unknown"):
        lines.append(f"| {rating} | {int(counts.get(rating, 0))} |")

    def _add_table(title: str, sub: pd.DataFrame) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Symbol | Risk Score | Rating | Vol (30d ann) | Beta (252d) | MDD (252d) | Neg Sent Freq (30d) | Components Used |",
                "|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['symbol']} | {_fmt_float(r['risk_score'], 2)} | {r['risk_rating']} | "
                f"{_fmt_float(r['vol'], 2, pct=True)} | {_fmt_float(r['beta'], 2)} | "
                f"{_fmt_float(r['mdd'], 2, pct=True)} | {_fmt_float(r['neg_sent_freq'], 1, pct=True)} | "
                f"`{r['components_used'] or 'none'}` |"
            )

    _add_table("5 Highest-Risk Stocks", top5)
    _add_table("5 Lowest-Risk Stocks", bot5)
    _add_table("Full NIFTY 50 Risk Table", ordered)
    lines.append("")
    return "\n".join(lines)


def write_risk_snapshot(
    ds: str,
    *,
    output_path: Path | str = DEFAULT_SNAPSHOT_PATH,
) -> pd.DataFrame:
    """
    Validate `ds`, load OHLCV / index / sentiment up to `ds`, score all stocks,
    and write `reports/signals/risk_snapshot.md`. Refuses non-trading days without
    touching `output_path`.
    """
    ds_d = _to_date(ds)
    ds_str = ds_d.isoformat()
    if not is_nse_trading_day(ds_str):
        raise ValueError(
            f"Refusing to generate risk snapshot for non-trading day {ds_str} (weekend or NSE holiday)."
        )

    panel = load_panel()
    index_df = load_index()
    sentiment_df = load_daily_sentiment(end_date=ds_d)

    df = risk_scores_for_date(ds_str, panel, index_df, sentiment_df)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_format_snapshot_markdown(ds_str, df), encoding="utf-8")
    logger.info("write_risk_snapshot: wrote %s (%d symbols)", out_path, len(df))
    return df


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.3-S7: Compute composite risk scores and write risk_snapshot.md."
    )
    parser.add_argument(
        "--ds",
        required=True,
        help="Trading date YYYY-MM-DD (rejects weekends and NSE holidays).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help=f"Output markdown path (default: {DEFAULT_SNAPSHOT_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        df = write_risk_snapshot(args.ds, output_path=args.output)
    except ValueError as exc:
        logger.error("risk snapshot aborted: %s", exc)
        return 1
    logger.info("risk snapshot complete for %s (%d rows)", args.ds, len(df))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
