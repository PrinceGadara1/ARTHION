"""
tests/test_no_torch_import.py

Task F5: Verify that importing signal modules (`src.signals.generate_signals`,
`src.signals.risk`) never imports `torch`, and test `src.utils.calendar.is_nse_trading_day`.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from src.utils import calendar as calendar_mod


def test_signals_import_does_not_load_torch() -> None:
    code = (
        "import sys; "
        "import src.signals.generate_signals; "
        "import src.signals.risk; "
        "assert 'torch' not in sys.modules, f'torch unexpectedly imported: {sys.modules[\"torch\"]}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_api_import_does_not_load_torch_or_chromadb() -> None:
    code = (
        "import sys; "
        "import src.api.main; "
        "forbidden = [m for m in ('torch', 'chromadb') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden heavy imports loaded at API import time: {forbidden}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_is_nse_trading_day_weekend_weekday_and_holiday(monkeypatch: pytest.MonkeyPatch) -> None:
    # Saturday and Sunday must return False
    assert calendar_mod.is_nse_trading_day("2026-12-05") is False
    assert calendar_mod.is_nse_trading_day("2026-12-06") is False

    # Regular weekday not in holidays returns True
    assert calendar_mod.is_nse_trading_day("2026-12-09") is True

    # Listed NSE holiday returns False
    monkeypatch.setattr(calendar_mod, "NSE_HOLIDAYS", frozenset({"2026-12-09"}))
    assert calendar_mod.is_nse_trading_day("2026-12-09") is False
