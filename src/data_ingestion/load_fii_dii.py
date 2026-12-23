"""
src/data_ingestion/load_fii_dii.py

Step 2.3-S1: Load daily FII/DII cash-market flows (Rs crore) from CSV files
into TimescaleDB table `fii_dii_flows` via DataStore.upsert_fii_dii.

Supports both NSE long format (Category=FII/FPI and DII rows per date) and wide
format, dd-Mon-yyyy or ISO dates, thousands commas, missing net (= buy - sell),
net-consistency warnings (> 1 cr), and future-date rejection.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
import io
import math
from pathlib import Path
import re
import sys
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from config import settings
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")
NSE_FIIDII_URL = "https://www.nseindia.com/api/fiidiiTradeReact"
TIGZIG_FIIDII_CSV_URL = (
    "https://huggingface.co/datasets/amarharolikar/india-fpi-fii-dii-mutual-fund-flows"
    "/resolve/main/india_nse_provisional_fii_dii_daily.csv"
)
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/reports/fii-dii",
}
_DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y")
_OUTPUT_COLS = [
    "trade_date",
    "fii_buy",
    "fii_sell",
    "fii_net",
    "dii_buy",
    "dii_sell",
    "dii_net",
    "source",
]


def _normalize_header(name: str) -> str:
    """Lowercase and collapse non-alphanumeric characters to single underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _parse_date(val: Any) -> date | None:
    """Parse dd-Mon-yyyy, ISO yyyy-mm-dd, or common date variants."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip().strip('"').strip("'")
    if not s or s.lower() in {"nan", "nat", "none", "null", "-"}:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _parse_number(val: Any) -> float:
    """Parse numeric field stripping thousands commas and whitespace."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().strip('"').strip("'")
    if not s or s.lower() in {"-", "--", "na", "n/a", "nan", "none", "null"}:
        return float("nan")
    s = s.replace(",", "").replace(" ", "")
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _classify_metric(tokens: set[str]) -> str | None:
    # Check "net" first so headers like "FII_Net_Purchase/Sales" classify as "net", not "buy".
    if "net" in tokens:
        return "net"
    if tokens & {"buy", "purchase", "purchases"}:
        return "buy"
    if tokens & {"sell", "sale", "sales"}:
        return "sell"
    return None


def _classify_category(raw_cat: Any) -> str | None:
    if raw_cat is None or (isinstance(raw_cat, float) and math.isnan(raw_cat)):
        return None
    s = str(raw_cat).strip().upper()
    if not s:
        return None
    if "FII" in s or "FPI" in s:
        return "fii"
    if "DII" in s:
        return "dii"
    return None


def _find_date_col(norm_cols: list[str]) -> str | None:
    for candidate in ("trade_date", "date"):
        if candidate in norm_cols:
            return candidate
    for col in norm_cols:
        if "date" in col.split("_"):
            return col
    return None


def _apply_net_rules(
    df: pd.DataFrame,
    source_name: str,
) -> pd.DataFrame:
    """Fill missing net = buy - sell and warn when |net - (buy - sell)| > 1 cr."""
    out = df.copy()
    for side in ("fii", "dii"):
        buy_col = f"{side}_buy"
        sell_col = f"{side}_sell"
        net_col = f"{side}_net"

        for idx in out.index:
            buy = out.at[idx, buy_col]
            sell = out.at[idx, sell_col]
            net = out.at[idx, net_col]
            has_buy = pd.notna(buy)
            has_sell = pd.notna(sell)
            has_net = pd.notna(net)

            if not has_net and has_buy and has_sell:
                out.at[idx, net_col] = float(buy) - float(sell)
            elif has_net and has_buy and has_sell:
                expected = float(buy) - float(sell)
                diff = abs(float(net) - expected)
                if diff > 1.0:
                    logger.warning(
                        "%s net mismatch on %s (%s): net=%.2f vs buy-sell=%.2f (diff=%.2f > 1.0 cr)",
                        source_name,
                        out.at[idx, "trade_date"],
                        side.upper(),
                        float(net),
                        expected,
                        diff,
                    )
    return out


def parse_fii_dii_csv(
    source: str | Path | io.TextIOBase,
    *,
    source_name: str | None = None,
    as_of_date: date | None = None,
) -> pd.DataFrame:
    """
    Parse a single FII/DII CSV (file path or text buffer) into canonical wide columns.

    Rejects rows with trade_date > as_of_date (defaults to current IST date),
    computes net = buy - sell when missing, warns if |net - (buy - sell)| > 1,
    and deduplicates on trade_date keeping the last occurrence.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        name = source_name or path.name
        raw_df = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        name = source_name or "csv_stream"
        raw_df = pd.read_csv(source, dtype=str, keep_default_na=False)

    if raw_df.empty:
        logger.warning("%s is empty — 0 rows parsed", name)
        return pd.DataFrame(columns=_OUTPUT_COLS)

    # Normalize column headers while preserving uniqueness if duplicates exist.
    norm_cols: list[str] = []
    seen_cols: dict[str, int] = {}
    for col in raw_df.columns:
        base = _normalize_header(col)
        if base in seen_cols:
            seen_cols[base] += 1
            norm_cols.append(f"{base}_{seen_cols[base]}")
        else:
            seen_cols[base] = 0
            norm_cols.append(base)
    raw_df.columns = norm_cols

    date_col = _find_date_col(norm_cols)
    if date_col is None:
        raise ValueError(f"{name}: could not identify a date column in headers {norm_cols}")

    # Detect wide format columns vs long format columns.
    wide_map: dict[str, str] = {}
    for col in norm_cols:
        if col == date_col:
            continue
        tokens = set(col.split("_"))
        side = "fii" if (tokens & {"fii", "fpi"}) else ("dii" if "dii" in tokens else None)
        metric = _classify_metric(tokens)
        if side and metric:
            wide_map[col] = f"{side}_{metric}"
        elif side and col in {"fii", "fpi", "fii_fpi", "dii"}:
            # Bare net-only columns (e.g. TenX CSV: date,fii,dii,source)
            wide_map[col] = f"{side}_net"

    today_ist = as_of_date or datetime.now(_IST).date()

    if wide_map:
        parsed_rows: list[dict[str, Any]] = []
        for row_num, row in raw_df.iterrows():
            td = _parse_date(row[date_col])
            if td is None:
                logger.warning("%s row %d: skipping unparseable date %r", name, row_num + 2, row[date_col])
                continue
            if td > today_ist:
                logger.warning("Rejecting future trade_date %s (> %s) in %s", td, today_ist, name)
                continue
            rec: dict[str, Any] = {
                "trade_date": td,
                "fii_buy": float("nan"),
                "fii_sell": float("nan"),
                "fii_net": float("nan"),
                "dii_buy": float("nan"),
                "dii_sell": float("nan"),
                "dii_net": float("nan"),
                "source": name,
            }
            for src_col, dst_col in wide_map.items():
                rec[dst_col] = _parse_number(row[src_col])
            parsed_rows.append(rec)

        if not parsed_rows:
            return pd.DataFrame(columns=_OUTPUT_COLS)

        df = pd.DataFrame(parsed_rows)
        dup_count = int(df.duplicated(subset=["trade_date"], keep="last").sum())
        if dup_count > 0:
            logger.warning("%s: deduplicating %d duplicate trade_date row(s)", name, dup_count)
        df = df.drop_duplicates(subset=["trade_date"], keep="last").reset_index(drop=True)
        df = _apply_net_rules(df, name)
        return df.sort_values("trade_date").reset_index(drop=True)[_OUTPUT_COLS]

    # Long format: needs category/group + generic buy/sell/net columns
    cat_col = next(
        (
            c
            for c in norm_cols
            if c in {"category", "group", "participant", "investor_type", "client_type", "type"}
        ),
        None,
    )
    generic_cols: dict[str, str] = {}
    for col in norm_cols:
        if col in {date_col, cat_col, "scope"}:
            continue
        metric = _classify_metric(set(col.split("_")))
        if metric and metric not in generic_cols:
            generic_cols[metric] = col

    if cat_col is None or not generic_cols:
        raise ValueError(
            f"{name}: unrecognized FII/DII CSV format; headers={norm_cols}"
        )

    # If a `scope` column is present (e.g. Tigzig NSE provisional CSV with both
    # "All exchanges" and "NSE" rows), prefer "All exchanges" combined cash-market flows.
    if "scope" in norm_cols:
        scopes = raw_df["scope"].astype(str).str.strip().str.lower()
        if (scopes == "all exchanges").any():
            raw_df = raw_df.loc[scopes == "all exchanges"].copy()

    by_date: dict[date, dict[str, Any]] = {}
    for row_num, row in raw_df.iterrows():
        td = _parse_date(row[date_col])
        if td is None:
            logger.warning("%s row %d: skipping unparseable date %r", name, row_num + 2, row[date_col])
            continue
        if td > today_ist:
            logger.warning("Rejecting future trade_date %s (> %s) in %s", td, today_ist, name)
            continue
        side = _classify_category(row[cat_col])
        if side is None:
            logger.warning("%s row %d: skipping unrecognized category %r", name, row_num + 2, row[cat_col])
            continue

        if td not in by_date:
            by_date[td] = {
                "trade_date": td,
                "fii_buy": float("nan"),
                "fii_sell": float("nan"),
                "fii_net": float("nan"),
                "dii_buy": float("nan"),
                "dii_sell": float("nan"),
                "dii_net": float("nan"),
                "source": name,
            }
        rec = by_date[td]
        for metric, src_col in generic_cols.items():
            key = f"{side}_{metric}"
            if pd.notna(rec[key]):
                logger.warning("%s: duplicate (%s, %s) row; keeping latest", name, td, side.upper())
            rec[key] = _parse_number(row[src_col])

    if not by_date:
        return pd.DataFrame(columns=_OUTPUT_COLS)

    df = pd.DataFrame(list(by_date.values()))
    df = _apply_net_rules(df, name)
    return df.sort_values("trade_date").reset_index(drop=True)[_OUTPUT_COLS]


def parse_nse_fiidii_json(
    payload: list[dict[str, Any]],
    *,
    source_name: str = "nse_fiidiiTradeReact",
    as_of_date: date | None = None,
) -> pd.DataFrame:
    """
    Parse JSON rows from NSE's ``/api/fiidiiTradeReact`` endpoint into canonical
    wide columns matching ``fii_dii_flows``.
    """
    if not isinstance(payload, list) or not payload:
        logger.warning("%s returned empty or non-list payload", source_name)
        return pd.DataFrame(columns=_OUTPUT_COLS)

    today_ist = as_of_date or datetime.now(_IST).date()
    by_date: dict[date, dict[str, Any]] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        td = _parse_date(entry.get("date"))
        if td is None:
            logger.warning("%s: skipping unparseable date %r", source_name, entry.get("date"))
            continue
        if td > today_ist:
            logger.warning("Rejecting future trade_date %s (> %s) in %s", td, today_ist, source_name)
            continue
        side = _classify_category(entry.get("category"))
        if side is None:
            logger.warning("%s: skipping unrecognized category %r", source_name, entry.get("category"))
            continue

        rec = by_date.setdefault(
            td,
            {
                "trade_date": td,
                "fii_buy": float("nan"),
                "fii_sell": float("nan"),
                "fii_net": float("nan"),
                "dii_buy": float("nan"),
                "dii_sell": float("nan"),
                "dii_net": float("nan"),
                "source": source_name,
            },
        )
        rec[f"{side}_buy"] = _parse_number(entry.get("buyValue"))
        rec[f"{side}_sell"] = _parse_number(entry.get("sellValue"))
        rec[f"{side}_net"] = _parse_number(entry.get("netValue"))

    if not by_date:
        return pd.DataFrame(columns=_OUTPUT_COLS)

    df = pd.DataFrame(list(by_date.values()))
    df = _apply_net_rules(df, source_name)
    return df.sort_values("trade_date").reset_index(drop=True)[_OUTPUT_COLS]


def fetch_tigzig_fii_dii_csv(
    *,
    as_of_date: date | None = None,
    session: Any | None = None,
    url: str = TIGZIG_FIIDII_CSV_URL,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """
    Fetch the rolling daily NSE provisional FII/DII CSV mirror hosted on Hugging Face.
    Useful both for catching up missed days and as a fallback when NSE blocks a request.
    """
    own_session = session is None
    http = session if session is not None else requests.Session()
    try:
        resp = http.get(url, headers={"User-Agent": _NSE_HEADERS["User-Agent"]}, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"TigZig FII/DII CSV mirror returned HTTP {resp.status_code}")
        text = resp.text
    finally:
        if own_session and hasattr(http, "close"):
            http.close()

    return parse_fii_dii_csv(
        io.StringIO(text),
        source_name="tigzig_nse_provisional_fii_dii_daily",
        as_of_date=as_of_date,
    )


def fetch_nse_fii_dii_daily(
    *,
    ds: DataStore | None = None,
    as_of_date: date | None = None,
    session: Any | None = None,
    url: str = NSE_FIIDII_URL,
    mirror_url: str | None = TIGZIG_FIIDII_CSV_URL,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """
    Fetch latest provisional cash-market FII/DII flows from NSE's public
    ``/api/fiidiiTradeReact`` JSON endpoint (and optionally backfill/fall back
    using the rolling TigZig Hugging Face CSV mirror), then idempotently upsert
    into TimescaleDB.
    """
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    own_session = session is None
    http = session if session is not None else requests.Session()
    try:
        # 1. Rolling mirror catches up any missed recent sessions.
        if mirror_url:
            try:
                mirror_df = fetch_tigzig_fii_dii_csv(
                    as_of_date=as_of_date,
                    session=http,
                    url=mirror_url,
                    timeout=max(timeout, 20.0),
                )
                if not mirror_df.empty:
                    frames.append(mirror_df)
            except Exception as exc:
                errors.append(f"mirror: {exc}")
                logger.warning("fetch_nse_fii_dii_daily mirror failed: %s", exc)

        # 2. NSE live API takes precedence for the latest session.
        try:
            resp = http.get(url, headers=_NSE_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                raise RuntimeError(f"NSE FII/DII API returned HTTP {resp.status_code}")
            nse_df = parse_nse_fiidii_json(resp.json(), as_of_date=as_of_date)
            if not nse_df.empty:
                frames.append(nse_df)
        except Exception as exc:
            errors.append(f"nse: {exc}")
            logger.warning("fetch_nse_fii_dii_daily NSE endpoint failed: %s", exc)
    finally:
        if own_session and hasattr(http, "close"):
            http.close()

    if not frames:
        raise RuntimeError("All FII/DII sources failed: " + "; ".join(errors))

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values("trade_date")
        .drop_duplicates(subset=["trade_date"], keep="last")
        .reset_index(drop=True)
    )

    own_ds = ds is None
    active_ds = DataStore() if own_ds else ds
    try:
        written = active_ds.upsert_fii_dii(combined)
    finally:
        if own_ds:
            active_ds.close()

    trade_dates = [d.isoformat() for d in combined["trade_date"]]
    logger.info(
        "fetch_nse_fii_dii_daily: upserted %d row(s) range=%s..%s errors=%s",
        written,
        trade_dates[0],
        trade_dates[-1],
        errors,
    )
    return {
        "rows_upserted": written,
        "trade_date_min": trade_dates[0],
        "trade_date_max": trade_dates[-1],
        "warnings": errors,
    }


def load_fii_dii(
    file_path: str | Path | None = None,
    *,
    ds: DataStore | None = None,
    as_of_date: date | None = None,
) -> int:
    """
    Load FII/DII CSV(s) from `file_path` or all `*.csv` files in `settings.FII_DII_DIR`
    and upsert into TimescaleDB `fii_dii_flows`.
    """
    if file_path is not None:
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"FII/DII CSV file not found: {p}")
        csv_files = [p]
    else:
        csv_dir = Path(settings.FII_DII_DIR)
        if not csv_dir.is_dir():
            logger.warning("FII_DII_DIR does not exist: %s — skipping load", csv_dir)
            return 0
        csv_files = sorted(csv_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No *.csv files found in %s — skipping load", csv_dir)
            return 0

    frames: list[pd.DataFrame] = []
    for csv_file in csv_files:
        parsed = parse_fii_dii_csv(csv_file, as_of_date=as_of_date)
        logger.info("Parsed %d valid FII/DII date row(s) from %s", len(parsed), csv_file.name)
        if not parsed.empty:
            frames.append(parsed)

    if not frames:
        logger.warning("No valid FII/DII rows parsed from %d file(s)", len(csv_files))
        return 0

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")

    own_ds = ds is None
    if own_ds:
        ds = DataStore()
    try:
        written = ds.upsert_fii_dii(combined)
    finally:
        if own_ds:
            ds.close()

    logger.info("load_fii_dii: upserted %d row(s) into fii_dii_flows", written)
    return written


def _build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog or "python -m src.data_ingestion.load_fii_dii",
        description="Load NSE FII/DII cash-market flow CSVs into TimescaleDB.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional single CSV file path (defaults to all *.csv in settings.FII_DII_DIR).",
    )
    parser.add_argument(
        "--fetch-latest",
        action="store_true",
        help="Fetch the latest provisional daily flows from NSE's /api/fiidiiTradeReact endpoint.",
    )
    return parser


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    args = _build_parser(prog=prog).parse_args(argv)
    if args.fetch_latest:
        fetch_nse_fii_dii_daily()
    else:
        load_fii_dii(file_path=args.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
