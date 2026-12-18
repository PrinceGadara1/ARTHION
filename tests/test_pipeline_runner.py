"""
tests/test_pipeline_runner.py

Step 1.4 — Offline unit tests for the pipeline orchestration layer.

All network calls (download_all, build_daily_snapshot, fetch_fundamentals,
load_ohlcv_from_csv_dir, load_news_from_snapshot) are replaced with
unittest.mock.patch so this test suite requires NO network access, NO
running databases, and NO docker containers.

Run:
    pytest tests/test_pipeline_runner.py -v
    pytest tests/test_pipeline_runner.py -v -m "not integration"
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers — synthetic data factories
# ---------------------------------------------------------------------------

def _synthetic_ohlcv_df(symbol: str = "TESTSTOCK", n: int = 5) -> pd.DataFrame:
    """Return a minimal OHLCV DataFrame matching the schema used by DataStore."""
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "symbol":    symbol,
            "timestamp": dates,
            "date":      dates,            # for compute_indicators compatibility
            "open":      [100.0 + i for i in range(n)],
            "high":      [105.0 + i for i in range(n)],
            "low":       [98.0 + i for i in range(n)],
            "close":     [103.0 + i for i in range(n)],
            "adj_close": [103.0 + i for i in range(n)],
            "volume":    [1_000_000 + i * 10_000 for i in range(n)],
            "vwap":      [102.0 + i for i in range(n)],
        }
    )


def _synthetic_indicator_df(symbol: str = "TESTSTOCK", n: int = 5) -> pd.DataFrame:
    """Return a DataFrame with indicator columns that DataStore.insert_indicators expects."""
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "symbol":    symbol,
            "timestamp": dates,
            "sma_20":    [100.0 + i for i in range(n)],
            "sma_50":    [None] * n,
            "sma_200":   [None] * n,
        }
    )


# ---------------------------------------------------------------------------
# stage_download_ohlcv
# ---------------------------------------------------------------------------

class TestStageDownloadOhlcv:
    """
    Tests that stage_download_ohlcv() correctly aggregates the dict returned
    by download_all() into a summary dict — without hitting yfinance.

    Patch target: `src.pipeline.pipeline_runner.download_all` — the name as
    it is *bound* in pipeline_runner's namespace (via module-level import).
    This is the standard mock.patch convention: patch where it's *used*, not
    where it's *defined*.
    """

    def test_success_counts_correctly(self):
        """All tickers succeed → succeeded == total, failed == 0."""
        fake_results = {"RELIANCE.NS": 5, "TCS.NS": 4, "INFY.NS": 3}

        with patch(
            "src.pipeline.pipeline_runner.download_all",
            return_value=fake_results,
        ):
            from src.pipeline.pipeline_runner import stage_download_ohlcv
            result = stage_download_ohlcv(tickers=list(fake_results.keys()))

        assert result["succeeded"] == 3
        assert result["failed"] == 0
        assert result["total_rows"] == 12

    def test_partial_failure_counted(self):
        """Some tickers return 0 rows → counted as failed."""
        fake_results = {"RELIANCE.NS": 5, "FAIL.NS": 0}

        with patch(
            "src.pipeline.pipeline_runner.download_all",
            return_value=fake_results,
        ):
            from src.pipeline.pipeline_runner import stage_download_ohlcv
            result = stage_download_ohlcv(tickers=list(fake_results.keys()))

        assert result["succeeded"] == 1
        assert result["failed"] == 1

    def test_all_fail_returns_zero_rows(self):
        """Every ticker returns 0 → total_rows==0."""
        fake_results = {"A.NS": 0, "B.NS": 0}

        with patch(
            "src.pipeline.pipeline_runner.download_all",
            return_value=fake_results,
        ):
            from src.pipeline.pipeline_runner import stage_download_ohlcv
            result = stage_download_ohlcv(tickers=list(fake_results.keys()))

        assert result["total_rows"] == 0


# ---------------------------------------------------------------------------
# stage_compute_indicators
# ---------------------------------------------------------------------------

class TestStageComputeIndicators:
    """
    Tests for the indicators stage.  We patch:
      * load_all_stocks → returns a dict of synthetic DataFrames
      * DataStore       → a MagicMock that records upsert_indicators calls

    Patch targets are `src.pipeline.pipeline_runner.*` where the functions
    are used by stage_compute_indicators.
    """

    def test_upserts_indicators_for_each_stock(self):
        """One DataStore.upsert_indicators call per stock in load_all_stocks."""
        stocks = {
            "RELIANCE": _synthetic_ohlcv_df("RELIANCE", 250),
            "TCS":      _synthetic_ohlcv_df("TCS", 250),
        }

        mock_ds = MagicMock()
        mock_ds.__enter__ = MagicMock(return_value=mock_ds)
        mock_ds.__exit__ = MagicMock(return_value=False)
        mock_ds.upsert_indicators.return_value = 250

        with (
            patch("src.pipeline.pipeline_runner.load_all_stocks", return_value=stocks),
            patch("src.pipeline.pipeline_runner.DataStore", return_value=mock_ds),
        ):
            from src.pipeline.pipeline_runner import stage_compute_indicators
            result = stage_compute_indicators()

        assert result == {"stocks_processed": 2, "rows_inserted": 500}
        assert mock_ds.upsert_indicators.call_count == 2
        mock_ds.insert_indicators.assert_not_called()

    def test_empty_stocks_returns_zero(self):
        """If no CSVs exist, the stage returns zeros and skips the DB call."""
        mock_ds = MagicMock()
        mock_ds.__enter__ = MagicMock(return_value=mock_ds)
        mock_ds.__exit__ = MagicMock(return_value=False)

        with (
            patch("src.pipeline.pipeline_runner.load_all_stocks", return_value={}),
            patch("src.pipeline.pipeline_runner.DataStore", return_value=mock_ds),
        ):
            from src.pipeline.pipeline_runner import stage_compute_indicators
            result = stage_compute_indicators()

        assert result["stocks_processed"] == 0
        assert result["rows_inserted"] == 0
        mock_ds.upsert_indicators.assert_not_called()
        mock_ds.insert_indicators.assert_not_called()

    def test_db_failure_isolated_per_symbol(self):
        """
        A DataStore exception on one symbol must NOT abort the remaining symbols.
        The stage should still report the number of successfully processed stocks.
        """
        stocks = {
            "RELIANCE": _synthetic_ohlcv_df("RELIANCE", 50),
            "TCS":      _synthetic_ohlcv_df("TCS", 50),
        }

        mock_ds = MagicMock()
        mock_ds.__enter__ = MagicMock(return_value=mock_ds)
        mock_ds.__exit__ = MagicMock(return_value=False)
        # First call raises; second succeeds.
        mock_ds.upsert_indicators.side_effect = [RuntimeError("DB error"), 50]

        with (
            patch("src.pipeline.pipeline_runner.load_all_stocks", return_value=stocks),
            patch("src.pipeline.pipeline_runner.DataStore", return_value=mock_ds),
        ):
            from src.pipeline.pipeline_runner import stage_compute_indicators
            result = stage_compute_indicators()

        assert result["stocks_processed"] == 2
        assert result["rows_inserted"] == 50

    def test_computes_full_indicators_and_aligns_utc_timestamps(self):
        """
        Regression test:
        - computes real SMA-20/50/200, RSI-14, MACD, and Bollinger values
          from close sorted ascending (matching src.analytics.indicators),
        - writes via DataStore.upsert_indicators (not insert_indicators),
        - converts IST CSV dates (e.g. '2021-11-08 00:00:00+05:30') to UTC
          matching load_to_db.py, and normalizes symbol names.
        """
        from src.analytics.indicators import bollinger, macd, rsi, sma

        n = 210
        ist_dates = pd.date_range("2021-11-08", periods=n, freq="D", tz="Asia/Kolkata")
        date_strings = [ts.strftime("%Y-%m-%d %H:%M:%S+05:30") for ts in ist_dates]
        closes = [100.0 + i * 0.5 + (i % 7) * 0.3 for i in range(n)]

        # Deliberately pass unsorted rows and lowercase padded symbol
        raw_df = pd.DataFrame({
            "date": date_strings,
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "adj_close": closes,
            "volume": [100_000] * n,
        }).iloc[::-1].reset_index(drop=True)

        captured: list[pd.DataFrame] = []
        mock_ds = MagicMock()
        mock_ds.__enter__ = MagicMock(return_value=mock_ds)
        mock_ds.__exit__ = MagicMock(return_value=False)
        mock_ds.upsert_indicators.side_effect = lambda df: (captured.append(df), len(df))[1]

        with (
            patch("src.pipeline.pipeline_runner.load_all_stocks", return_value={" reliance ": raw_df}),
            patch("src.pipeline.pipeline_runner.DataStore", return_value=mock_ds),
        ):
            from src.pipeline.pipeline_runner import stage_compute_indicators
            result = stage_compute_indicators()

        assert result == {"stocks_processed": 1, "rows_inserted": n}
        mock_ds.upsert_indicators.assert_called_once()
        mock_ds.insert_indicators.assert_not_called()

        out = captured[0]
        assert list(out.columns) == [
            "symbol", "timestamp",
            "sma_20", "sma_50", "sma_200",
            "rsi_14",
            "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower",
        ]
        assert (out["symbol"] == "RELIANCE").all()

        # Timestamps must match pd.to_datetime(..., utc=True) on sorted CSV dates
        expected_ts = pd.to_datetime(pd.Series(date_strings), utc=True)
        assert (out["timestamp"] == expected_ts).all()
        assert out["timestamp"].iloc[0] == pd.Timestamp("2021-11-07 18:30:00+00:00")

        # Non-null where warm-up permits (tail rows after 200-day warm-up)
        assert out["rsi_14"].iloc[14:].notna().all()
        assert out[["macd", "macd_signal", "macd_hist"]].iloc[35:].notna().all().all()
        assert out[["bb_upper", "bb_middle", "bb_lower"]].iloc[19:].notna().all().all()
        assert out["sma_20"].iloc[19:].notna().all()
        assert out["sma_50"].iloc[49:].notna().all()
        assert out["sma_200"].iloc[199:].notna().all()

        # Values match pure src.analytics.indicators functions on sorted close
        close_sorted = pd.Series(closes, dtype=float)
        assert np.allclose(out["sma_20"].dropna(), sma(close_sorted, 20).dropna())
        assert np.allclose(out["sma_50"].dropna(), sma(close_sorted, 50).dropna())
        assert np.allclose(out["sma_200"].dropna(), sma(close_sorted, 200).dropna())
        assert np.allclose(out["rsi_14"].dropna(), rsi(close_sorted, 14).dropna())
        expected_macd = macd(close_sorted, 12, 26, 9)
        assert np.allclose(out["macd"], expected_macd["macd"])
        assert np.allclose(out["macd_signal"], expected_macd["macd_signal"])
        assert np.allclose(out["macd_hist"], expected_macd["macd_hist"])
        expected_bb = bollinger(close_sorted, 20, 2)
        assert np.allclose(out["bb_upper"].dropna(), expected_bb["bb_upper"].dropna())
        assert np.allclose(out["bb_middle"].dropna(), expected_bb["bb_middle"].dropna())
        assert np.allclose(out["bb_lower"].dropna(), expected_bb["bb_lower"].dropna())


# ---------------------------------------------------------------------------
# stage_build_snapshot
# ---------------------------------------------------------------------------

class TestStageBuildSnapshot:
    """
    build_daily_snapshot and save_snapshot make network + FS calls.
    We patch both at their pipeline_runner-bound names and confirm the stage
    returns the path.
    """

    def test_returns_snapshot_path(self, tmp_path):
        fake_path = tmp_path / "snapshot_20250101.json"
        fake_path.touch()

        with (
            patch("src.pipeline.pipeline_runner.build_daily_snapshot", return_value={}),
            patch("src.pipeline.pipeline_runner.save_snapshot", return_value=fake_path),
        ):
            from src.pipeline.pipeline_runner import stage_build_snapshot
            result = stage_build_snapshot()

        assert result["snapshot_path"] == str(fake_path)


# ---------------------------------------------------------------------------
# stage_load_to_db
# ---------------------------------------------------------------------------

class TestStageLoadToDb:
    """
    Patches load_ohlcv_from_csv_dir and load_news_from_snapshot at their
    pipeline_runner-bound names.
    Uses tmp_path to simulate a directory containing a snapshot JSON file.
    """

    def test_loads_ohlcv_and_snapshot(self, tmp_path):
        # Create a fake snapshot file so the glob finds it.
        (tmp_path / "snapshot_20250101.json").write_text("{}")
        # Also fake a raw CSV dir (empty — load_ohlcv_from_csv_dir is patched anyway).
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        with (
            patch(
                "src.pipeline.pipeline_runner.load_ohlcv_from_csv_dir",
                return_value={"RELIANCE": 10, "TCS": 8},
            ),
            patch(
                "src.pipeline.pipeline_runner.load_news_from_snapshot",
                return_value=5,
            ),
        ):
            from src.pipeline.pipeline_runner import stage_load_to_db
            result = stage_load_to_db(raw_csv_dir=raw_dir, snapshot_dir=tmp_path)

        assert result["ohlcv_rows"] == 18
        assert result["news_articles"] == 5

    def test_no_snapshot_files_news_zero(self, tmp_path):
        """If SNAPSHOT_DIR is empty, news_articles should be 0 (not an error)."""
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        with patch(
            "src.pipeline.pipeline_runner.load_ohlcv_from_csv_dir",
            return_value={},
        ):
            from src.pipeline.pipeline_runner import stage_load_to_db
            result = stage_load_to_db(raw_csv_dir=raw_dir, snapshot_dir=tmp_path)

        assert result["news_articles"] == 0
        assert result["ohlcv_rows"] == 0


# ---------------------------------------------------------------------------
# stage_fetch_fundamentals
# ---------------------------------------------------------------------------

class TestStageFetchFundamentals:
    def test_returns_upserted_count(self):
        with patch(
            "src.pipeline.pipeline_runner.fetch_and_store_fundamentals",
            return_value=48,
        ):
            from src.pipeline.pipeline_runner import stage_fetch_fundamentals
            result = stage_fetch_fundamentals()

        assert result["rows_upserted"] == 48


# ---------------------------------------------------------------------------
# run_full_pipeline — integration of the orchestration logic
# ---------------------------------------------------------------------------

class TestRunFullPipeline:
    """
    Tests the top-level pipeline coordinator WITHOUT running any real stage —
    all five stages are patched to return synthetic results.

    Key invariant: a stage raising an exception must NOT abort the subsequent
    stages (stage-level error isolation).
    """

    # Patch targets shared across all test methods in this class.
    _PATCHES = {
        "download":     "src.pipeline.pipeline_runner.stage_download_ohlcv",
        "indicators":   "src.pipeline.pipeline_runner.stage_compute_indicators",
        "snapshot":     "src.pipeline.pipeline_runner.stage_build_snapshot",
        "load_to_db":   "src.pipeline.pipeline_runner.stage_load_to_db",
        "fundamentals": "src.pipeline.pipeline_runner.stage_fetch_fundamentals",
    }

    def _run_with_mocks(self, side_effects: dict) -> dict:
        """
        Convenience: start all stage patches, override side_effects for
        named stages, run the pipeline, and return the summary dict.
        """
        defaults = {k: MagicMock(return_value={}) for k in self._PATCHES}
        for name, se in side_effects.items():
            defaults[name].side_effect = se

        with (
            patch(self._PATCHES["download"],     defaults["download"]),
            patch(self._PATCHES["indicators"],   defaults["indicators"]),
            patch(self._PATCHES["snapshot"],     defaults["snapshot"]),
            patch(self._PATCHES["load_to_db"],   defaults["load_to_db"]),
            patch(self._PATCHES["fundamentals"], defaults["fundamentals"]),
        ):
            # Import here so the patches are already in place
            from src.pipeline import pipeline_runner
            return pipeline_runner.run_full_pipeline()

    def test_all_stages_run_when_enabled(self):
        """With all stages enabled, every stage function must be called."""
        mocks = {k: MagicMock(return_value={}) for k in self._PATCHES}

        with (
            patch(self._PATCHES["download"],     mocks["download"]),
            patch(self._PATCHES["indicators"],   mocks["indicators"]),
            patch(self._PATCHES["snapshot"],     mocks["snapshot"]),
            patch(self._PATCHES["load_to_db"],   mocks["load_to_db"]),
            patch(self._PATCHES["fundamentals"], mocks["fundamentals"]),
        ):
            from src.pipeline import pipeline_runner
            all_stages = [name for name, _ in pipeline_runner._ALL_STAGES]
            pipeline_runner.run_full_pipeline(enabled_stages=all_stages)

        for name, mock in mocks.items():
            mock.assert_called_once(), f"Stage '{name}' was not called"

    def test_stage_error_does_not_abort_subsequent_stages(self):
        """
        If stage_download_ohlcv raises, the remaining four stages must still execute.
        The error is recorded as a string in the summary dict.
        """
        mocks = {k: MagicMock(return_value={}) for k in self._PATCHES}
        mocks["download"].side_effect = RuntimeError("network down")

        with (
            patch(self._PATCHES["download"],     mocks["download"]),
            patch(self._PATCHES["indicators"],   mocks["indicators"]),
            patch(self._PATCHES["snapshot"],     mocks["snapshot"]),
            patch(self._PATCHES["load_to_db"],   mocks["load_to_db"]),
            patch(self._PATCHES["fundamentals"], mocks["fundamentals"]),
        ):
            from src.pipeline import pipeline_runner
            all_stages = [name for name, _ in pipeline_runner._ALL_STAGES]
            summary = pipeline_runner.run_full_pipeline(enabled_stages=all_stages)

        # The failed stage records an error string
        assert isinstance(summary["download_ohlcv"], str)
        assert "ERROR" in summary["download_ohlcv"]

        # Subsequent stages still ran
        mocks["indicators"].assert_called_once()
        mocks["snapshot"].assert_called_once()
        mocks["load_to_db"].assert_called_once()
        mocks["fundamentals"].assert_called_once()

    def test_subset_of_stages_respects_enabled_list(self):
        """Only the stages listed in enabled_stages should be called."""
        mocks = {k: MagicMock(return_value={}) for k in self._PATCHES}

        with (
            patch(self._PATCHES["download"],     mocks["download"]),
            patch(self._PATCHES["indicators"],   mocks["indicators"]),
            patch(self._PATCHES["snapshot"],     mocks["snapshot"]),
            patch(self._PATCHES["load_to_db"],   mocks["load_to_db"]),
            patch(self._PATCHES["fundamentals"], mocks["fundamentals"]),
        ):
            from src.pipeline import pipeline_runner
            pipeline_runner.run_full_pipeline(
                enabled_stages=["download_ohlcv", "fetch_fundamentals"]
            )

        mocks["download"].assert_called_once()
        mocks["fundamentals"].assert_called_once()
        mocks["indicators"].assert_not_called()
        mocks["snapshot"].assert_not_called()
        mocks["load_to_db"].assert_not_called()

    def test_summary_contains_key_per_enabled_stage(self):
        """The returned summary dict has exactly one key per enabled stage."""
        mocks = {k: MagicMock(return_value={"ok": True}) for k in self._PATCHES}
        enabled = ["download_ohlcv", "build_snapshot"]

        with (
            patch(self._PATCHES["download"],     mocks["download"]),
            patch(self._PATCHES["indicators"],   mocks["indicators"]),
            patch(self._PATCHES["snapshot"],     mocks["snapshot"]),
            patch(self._PATCHES["load_to_db"],   mocks["load_to_db"]),
            patch(self._PATCHES["fundamentals"], mocks["fundamentals"]),
        ):
            from src.pipeline import pipeline_runner
            summary = pipeline_runner.run_full_pipeline(enabled_stages=enabled)

        assert set(summary.keys()) == {"download_ohlcv", "build_snapshot"}

    def test_empty_enabled_stages_runs_nothing(self):
        """An empty enabled_stages list must produce an empty summary dict."""
        mocks = {k: MagicMock(return_value={}) for k in self._PATCHES}

        with (
            patch(self._PATCHES["download"],     mocks["download"]),
            patch(self._PATCHES["indicators"],   mocks["indicators"]),
            patch(self._PATCHES["snapshot"],     mocks["snapshot"]),
            patch(self._PATCHES["load_to_db"],   mocks["load_to_db"]),
            patch(self._PATCHES["fundamentals"], mocks["fundamentals"]),
        ):
            from src.pipeline import pipeline_runner
            summary = pipeline_runner.run_full_pipeline(enabled_stages=[])

        assert summary == {}
        for mock in mocks.values():
            mock.assert_not_called()
