"""
tests/test_load_fii_dii.py

Offline synthetic-CSV unit tests for Step 2.3-S1 FII/DII parser and loader.
"""

from __future__ import annotations

from datetime import date
import io
import logging
from pathlib import Path

import pandas as pd
import pytest

from src.data_ingestion.load_fii_dii import (
    fetch_nse_fii_dii_daily,
    load_fii_dii,
    parse_fii_dii_csv,
    parse_nse_fiidii_json,
)


class _MemoryStore:
    """Minimal in-memory DataStore stand-in keyed by trade_date for idempotency tests."""

    def __init__(self) -> None:
        self.rows: dict[date, dict] = {}
        self.closed = False

    def upsert_fii_dii(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        for rec in df.to_dict(orient="records"):
            self.rows[rec["trade_date"]] = rec
        return len(df)

    def close(self) -> None:
        self.closed = True


def test_parse_long_format_nse_csv_commas_and_dd_mon_yyyy() -> None:
    csv_text = (
        'CATEGORY ,DATE ,BUY VALUE (₹ Crores) ,SELL VALUE (₹ Crores) ,NET VALUE (₹ Crores)\n'
        'DII,"08-Dec-2026","12,345.67","10,000.00","2,345.67"\n'
        'FII/FPI,"08-Dec-2026","15,100.50","16,200.25","-1,099.75"\n'
        'DII,"07-Dec-2026","9,500.00","9,100.00","400.00"\n'
        'FII/FPI,"07-Dec-2026","11,000.00","10,250.00","750.00"\n'
    )
    df = parse_fii_dii_csv(
        io.StringIO(csv_text),
        source_name="nse_long.csv",
        as_of_date=date(2026, 12, 9),
    )

    assert len(df) == 2
    assert list(df["trade_date"]) == [date(2026, 12, 7), date(2026, 12, 8)]
    row = df.iloc[1]
    assert row["fii_buy"] == pytest.approx(15100.50)
    assert row["fii_sell"] == pytest.approx(16200.25)
    assert row["fii_net"] == pytest.approx(-1099.75)
    assert row["dii_buy"] == pytest.approx(12345.67)
    assert row["dii_sell"] == pytest.approx(10000.00)
    assert row["dii_net"] == pytest.approx(2345.67)
    assert row["source"] == "nse_long.csv"


def test_parse_wide_format_iso_missing_net_and_mismatch_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_text = (
        "Trade Date,FII Buy (Rs Cr),FII Sell (Rs Cr),FII Net,DII Buy,DII Sell,DII Net\n"
        '2026-12-04,"8,000.00","7,250.00","","6,100.00","5,900.00",""\n'
        '2026-12-05,"9,000.00","8,000.00","950.00","7,000.00","6,500.00","500.00"\n'
    )
    with caplog.at_level(logging.WARNING):
        df = parse_fii_dii_csv(
            io.StringIO(csv_text),
            source_name="wide.csv",
            as_of_date=date(2026, 12, 9),
        )

    assert len(df) == 2
    assert df.loc[0, "fii_net"] == pytest.approx(750.0)
    assert df.loc[0, "dii_net"] == pytest.approx(200.0)
    assert "net mismatch" in caplog.text


def test_duplicate_dates_and_future_date_rejection(
    caplog: pytest.LogCaptureFixture,
) -> None:
    csv_text = (
        "date,fii_buy,fii_sell,fii_net,dii_buy,dii_sell,dii_net\n"
        "2026-12-05,1000,900,100,800,750,50\n"
        "2026-12-05,1100,900,200,850,750,100\n"
        "2031-01-01,5000,4000,1000,3000,2500,500\n"
    )
    with caplog.at_level(logging.WARNING):
        df = parse_fii_dii_csv(
            io.StringIO(csv_text),
            source_name="dup_future.csv",
            as_of_date=date(2026, 12, 9),
        )

    assert len(df) == 1
    assert df.loc[0, "trade_date"] == date(2026, 12, 5)
    assert df.loc[0, "fii_net"] == pytest.approx(200.0)
    assert "Rejecting future trade_date 2031-01-01" in caplog.text


def test_load_fii_dii_directory_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_file = tmp_path / "fii_dii_dec.csv"
    csv_file.write_text(
        "Category,Date,Buy Value,Sell Value,Net Value\n"
        "FII/FPI,08-Dec-2026,\"10,000\",\"9,500\",\"500\"\n"
        "DII,08-Dec-2026,\"8,000\",\"7,700\",\"300\"\n"
        "FII/FPI,01-Jan-2031,\"9,000\",\"8,000\",\"1,000\"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.data_ingestion.load_fii_dii.settings.FII_DII_DIR", tmp_path)

    store = _MemoryStore()
    first = load_fii_dii(ds=store, as_of_date=date(2026, 12, 9))
    second = load_fii_dii(ds=store, as_of_date=date(2026, 12, 9))

    assert first == 1
    assert second == 1
    assert len(store.rows) == 1
    assert date(2026, 12, 8) in store.rows
    assert store.closed is False


def test_parse_kaggle_pravinpari_net_purchase_sales_headers() -> None:
    csv_text = (
        "Date,FII_Gross_Purchase,FII_Gross_Sales,FII_Net_Purchase/Sales,"
        "DII_Net_Purchase/Sales,DII_Gross_Sales,DII_Gross_Purchase\n"
        '14-Jul-2023,"10,200.50","8,100.25","2,100.25","-350.00","7,450.00","7,100.00"\n'
    )
    df = parse_fii_dii_csv(
        io.StringIO(csv_text),
        source_name="pravinpari.csv",
        as_of_date=date(2026, 12, 9),
    )

    assert len(df) == 1
    row = df.iloc[0]
    assert row["trade_date"] == date(2023, 7, 14)
    assert row["fii_buy"] == pytest.approx(10200.50)
    assert row["fii_sell"] == pytest.approx(8100.25)
    assert row["fii_net"] == pytest.approx(2100.25)
    assert row["dii_buy"] == pytest.approx(7100.00)
    assert row["dii_sell"] == pytest.approx(7450.00)
    assert row["dii_net"] == pytest.approx(-350.00)


def test_parse_tigzig_scope_group_and_tenx_bare_net() -> None:
    tigzig_csv = (
        "date,scope,group,buy_inr_crore,sell_inr_crore,net_inr_crore\n"
        "2026-12-07,All exchanges,DII,12000.0,8655.4,3344.6\n"
        "2026-12-07,All exchanges,FII/FPI,11000.0,10316.36,683.64\n"
        "2026-12-07,NSE,DII,10000.0,7000.0,3000.0\n"
        "2026-12-07,NSE,FII/FPI,9000.0,8500.0,500.0\n"
    )
    df_t = parse_fii_dii_csv(
        io.StringIO(tigzig_csv),
        source_name="tigzig.csv",
        as_of_date=date(2026, 12, 9),
    )
    assert len(df_t) == 1
    assert df_t.loc[0, "fii_net"] == pytest.approx(683.64)
    assert df_t.loc[0, "dii_net"] == pytest.approx(3344.6)

    tenx_csv = (
        "date,fii,dii,source\n"
        '2026-10-08,-12944.00,10703.00,"NSE, provisional cash-market net purchases, all exchanges"\n'
    )
    df_x = parse_fii_dii_csv(
        io.StringIO(tenx_csv),
        source_name="tenx.csv",
        as_of_date=date(2026, 12, 9),
    )
    assert len(df_x) == 1
    assert df_x.loc[0, "trade_date"] == date(2026, 10, 8)
    assert df_x.loc[0, "fii_net"] == pytest.approx(-12944.00)
    assert df_x.loc[0, "dii_net"] == pytest.approx(10703.00)
    assert pd.isna(df_x.loc[0, "fii_buy"])


def test_parse_nse_fiidii_json_and_daily_fetch() -> None:
    payload = [
        {"buyValue": "21493.93", "category": "DII", "date": "21-Dec-2026", "netValue": "7654.64", "sellValue": "13839.29"},
        {"buyValue": "13769.35", "category": "FII/FPI", "date": "21-Dec-2026", "netValue": "-9429.67", "sellValue": "23199.02"},
        {"buyValue": "100.00", "category": "FII/FPI", "date": "01-Jan-2031", "netValue": "10.00", "sellValue": "90.00"},
    ]
    df = parse_nse_fiidii_json(payload, as_of_date=date(2026, 12, 22))
    assert len(df) == 1
    assert df.loc[0, "trade_date"] == date(2026, 12, 21)
    assert df.loc[0, "fii_net"] == pytest.approx(-9429.67)
    assert df.loc[0, "dii_net"] == pytest.approx(7654.64)

    class _FakeResp:
        def __init__(self, status_code: int, *, json_data=None, text: str = "") -> None:
            self.status_code = status_code
            self._json = json_data
            self.text = text

        def json(self):
            return self._json

    class _FakeSession:
        def __init__(self, responses: dict[str, _FakeResp]) -> None:
            self._responses = responses

        def get(self, url: str, headers=None, timeout=None):
            return self._responses[url]

        def close(self) -> None:
            pass

    mirror_csv = (
        "date,scope,group,buy_inr_crore,sell_inr_crore,net_inr_crore\n"
        "2026-12-18,All exchanges,DII,22763.41,22914.20,-150.79\n"
        "2026-12-18,All exchanges,FII/FPI,34773.36,30647.19,4126.17\n"
    )
    sess = _FakeSession(
        {
            "https://mirror.example/fiidii.csv": _FakeResp(200, text=mirror_csv),
            "https://nse.example/fiidii": _FakeResp(200, json_data=payload[:2]),
        }
    )
    store = _MemoryStore()
    res = fetch_nse_fii_dii_daily(
        ds=store,
        as_of_date=date(2026, 12, 22),
        session=sess,
        url="https://nse.example/fiidii",
        mirror_url="https://mirror.example/fiidii.csv",
    )
    assert res["rows_upserted"] == 2
    assert res["trade_date_min"] == "2026-12-18"
    assert res["trade_date_max"] == "2026-12-21"
    assert store.rows[date(2026, 12, 18)]["fii_net"] == pytest.approx(4126.17)
    assert store.rows[date(2026, 12, 21)]["fii_net"] == pytest.approx(-9429.67)

    # Mirror still heals when NSE endpoint returns HTTP 403
    sess_403 = _FakeSession(
        {
            "https://mirror.example/fiidii.csv": _FakeResp(200, text=mirror_csv),
            "https://nse.example/fiidii": _FakeResp(403, text="Forbidden"),
        }
    )
    store2 = _MemoryStore()
    res2 = fetch_nse_fii_dii_daily(
        ds=store2,
        as_of_date=date(2026, 12, 22),
        session=sess_403,
        url="https://nse.example/fiidii",
        mirror_url="https://mirror.example/fiidii.csv",
    )
    assert res2["rows_upserted"] == 1
    assert len(res2["warnings"]) == 1
