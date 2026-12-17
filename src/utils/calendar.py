"""
src/utils/calendar.py

NSE trading-day helper decoupled from ML/torch forecasting modules.
Uses only standard library `datetime` and `config/nse_holidays.py`.
"""

from __future__ import annotations

from datetime import date
from typing import Iterable

from config.nse_holidays import NSE_HOLIDAYS


def is_nse_trading_day(ds: str, *, holidays: Iterable[str] | None = None) -> bool:
    """Return True if *ds* (YYYY-MM-DD) is a weekday and not in NSE_HOLIDAYS."""
    d = date.fromisoformat(ds)
    if d.weekday() >= 5:
        return False
    hols = NSE_HOLIDAYS if holidays is None else holidays
    if ds in hols:
        return False
    return True
