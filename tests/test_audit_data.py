"""
tests/test_audit_data.py

Offline unit tests using synthetic DataFrames for Step 2.2 data audit logic.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.forecasting.audit_data import (
    audit_symbol_ohlcv,
    detect_business_day_gaps,
    detect_suspect_days,
    evaluate_verdict,
    format_audit_report,
    normalize_ohlcv_dates,
)


def _utc_of_ist_midnight(dates: list[str]) -> list[pd.Timestamp]:
    """Convert YYYY-MM-DD strings representing IST midnight to UTC timestamps."""
    return [
        pd.Timestamp(d, tz="Asia/Kolkata").tz_convert("UTC")
        for d in dates
    ]


def test_normalize_ohlcv_dates_converts_utc_ist_midnight():
    df = pd.DataFrame(
        {
            "symbol": ["RELIANCE", "RELIANCE"],
            "timestamp": _utc_of_ist_midnight(["2024-01-16", "2024-01-15"]),
            "close": ["2500.5", "2480.0"],
            "volume": [1000, None],
        }
    )

    norm = normalize_ohlcv_dates(df)

    assert list(norm["trade_date"]) == [date(2024, 1, 15), date(2024, 1, 16)]
    assert norm["close"].dtype.kind == "f"
    assert int(norm["volume"].isna().sum()) == 1


def test_detect_business_day_gaps_flags_only_over_five_missing_weekdays():
    # Normal weekend (Fri -> Mon = 0 missing weekdays)
    # 5 missing weekdays (Mon 2024-01-01 -> Tue 2024-01-09 = 5 missing weekdays -> NOT flagged)
    # 6 missing weekdays (Tue 2024-01-09 -> Thu 2024-01-18 = 6 missing weekdays -> FLAGGED)
    dates = [
        date(2023, 12, 29),  # Fri
        date(2024, 1, 1),    # Mon
        date(2024, 1, 9),    # Tue (5 missed: Jan 2,3,4,5,8)
        date(2024, 1, 18),   # Thu (6 missed: Jan 10,11,12,15,16,17)
    ]

    gaps = detect_business_day_gaps(dates, max_missing_bdays=5)

    assert len(gaps) == 1
    assert gaps[0] == {
        "start_date": date(2024, 1, 9),
        "end_date": date(2024, 1, 18),
        "missing_bdays": 6,
    }


def test_detect_suspect_days_flags_large_positive_and_negative_returns():
    df = pd.DataFrame(
        {
            "symbol": ["TCS"] * 5,
            "timestamp": _utc_of_ist_midnight(
                ["2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06", "2024-02-07"]
            ),
            # Returns: +10% (ok), +25% (suspect), -25% (suspect), +5% (ok)
            "close": [100.0, 110.0, 137.5, 103.125, 108.28125],
            "volume": [1000, 1200, 1500, 1400, 1100],
        }
    )

    suspects = detect_suspect_days(df, threshold=0.20)

    assert len(suspects) == 2
    assert suspects[0]["trade_date"] == date(2024, 2, 5)
    assert np.isclose(suspects[0]["daily_return"], 0.25)
    assert suspects[1]["trade_date"] == date(2024, 2, 6)
    assert np.isclose(suspects[1]["daily_return"], -0.25)


def test_detect_suspect_days_ignores_nan_close_without_crashing():
    df = pd.DataFrame(
        {
            "symbol": ["INFY"] * 4,
            "timestamp": _utc_of_ist_midnight(
                ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06"]
            ),
            "close": [100.0, np.nan, 105.0, 106.0],
            "volume": [1000, 1000, np.nan, 1200],
        }
    )

    audit = audit_symbol_ohlcv("INFY", df)

    assert audit["rows"] == 4
    assert audit["nan_close"] == 1
    assert audit["nan_volume"] == 1
    assert audit["suspect_days"] == []


def test_evaluate_verdict_and_report_format():
    audits = [
        audit_symbol_ohlcv(
            f"SYM{i}",
            pd.DataFrame(
                {
                    "symbol": [f"SYM{i}"],
                    "timestamp": _utc_of_ist_midnight(
                        ["2017-01-02"] if i < 9 else ["2020-01-02"]
                    ),
                    "close": [100.0],
                    "volume": [1000],
                }
            ),
        )
        for i in range(10)
    ]

    verdict = evaluate_verdict(audits, min_coverage=0.90)
    assert verdict["passed"] is True
    assert verdict["meeting_cutoff"] == 9
    assert verdict["total_symbols"] == 10

    report = format_audit_report(
        audits,
        sentiment_summary={"exists": False},
        verdict=verdict,
    )
    last_line = report.strip().splitlines()[-1]
    assert last_line.startswith("VERDICT: PASS")
    assert "earliest date <= 2017-06-30" in last_line
