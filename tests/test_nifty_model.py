"""
tests/test_nifty_model.py

Offline synthetic tests for NIFTY walk-forward evaluation, permutation check,
ensemble uncertainty (prob_std >= 0), F4 driver exclusion, and prediction
round-trip (Step 2.4-S9).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.nifty.features_nifty import NIFTY_FEATURE_COLUMNS
from src.nifty.run_nifty import (
    assemble_nifty_dataset,
    compute_shap_drivers_for_row,
    fit_xgb_ensemble,
    predict_nifty_for_ds,
    run_walkforward_evaluation,
    yearly_expanding_splits,
)


class FakeNiftyStore:
    """In-memory fake DataStore for NIFTY prediction round-trip tests."""

    def __init__(self) -> None:
        self.rows: dict[date, dict[str, Any]] = {}

    def upsert_nifty_prediction(self, row: dict[str, Any]) -> int:
        td = pd.to_datetime(row["trade_date"]).date()
        self.rows[td] = dict(row)
        return 1

    def get_latest_nifty_prediction(self, trade_date: str | date | None = None) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame()
        if trade_date is not None:
            td = pd.to_datetime(trade_date).date()
            rec = self.rows.get(td)
            return pd.DataFrame([rec]) if rec else pd.DataFrame()
        latest_td = max(self.rows)
        return pd.DataFrame([self.rows[latest_td]])


def _make_synthetic_market(
    start: str = "2018-01-01",
    periods: int = 1050,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [d.date() for d in pd.bdate_range(start=start, periods=periods)]

    idx_closes = 11000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=periods))
    index_df = pd.DataFrame({"trade_date": dates, "close": idx_closes})

    panel_rows = []
    for sym, p0, v0 in (("RELIANCE", 1200.0, 4e6), ("TCS", 2100.0, 2e6)):
        c = p0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, size=periods))
        v = v0 * rng.uniform(0.8, 1.2, size=periods)
        for d, ci, vi in zip(dates, c, v):
            panel_rows.append({"symbol": sym, "trade_date": d, "close": float(ci), "volume": float(vi)})
    panel = pd.DataFrame(panel_rows)

    flows_df = pd.DataFrame(
        {
            "trade_date": dates,
            "fii_net": rng.normal(0.0, 700.0, size=periods),
            "dii_net": rng.normal(100.0, 500.0, size=periods),
        }
    )

    macro_rows = []
    for series, base in (("SPX", 2800.0), ("INDIAVIX", 16.0), ("USDINR", 74.0), ("BRENT", 65.0)):
        vals = base * np.cumprod(1.0 + rng.normal(0.0001, 0.008, size=periods))
        for d, val in zip(dates, vals):
            macro_rows.append({"series": series, "trade_date": d, "close": float(val)})
    macro_df = pd.DataFrame(macro_rows)
    return index_df, panel, flows_df, macro_df


def test_walkforward_folds_never_overlap() -> None:
    dates = [d.date() for d in pd.bdate_range("2018-01-01", periods=1300)]
    folds = yearly_expanding_splits(dates, years=(2019, 2020, 2021, 2022), gap=1)
    assert len(folds) == 4

    seen_test_dates: set[date] = set()
    for yr, train_d, test_d in folds:
        assert all(d.year == yr for d in test_d)
        assert max(train_d) < min(test_d)
        # Embargo >= 1 trading day strictly between max(train) and min(test)
        gap_count = sum(1 for d in dates if max(train_d) < d < min(test_d))
        assert gap_count >= 1
        assert set(train_d).isdisjoint(test_d)
        assert seen_test_dates.isdisjoint(test_d)
        seen_test_dates.update(test_d)


def test_permutation_shuffled_labels_auc_near_half(tmp_path: Path) -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_market(periods=1050, seed=123)
    dataset_df = assemble_nifty_dataset(index_df, panel, flows_df, macro_df)

    res = run_walkforward_evaluation(
        dataset_df,
        NIFTY_FEATURE_COLUMNS,
        years=(2019, 2020, 2021),
        gap=1,
        shuffle_labels=True,
        report_path=None,
        models_dir=None,
    )
    auc = res["overall"]["XGBoost (calibrated)"]["roc_auc"]
    assert 0.45 <= auc <= 0.55, f"Expected shuffled-label AUC in [0.45, 0.55], got {auc:.4f}"
    assert (res["oos_df"]["prob_std"] >= 0.0).all()


def test_predict_nifty_round_trip_and_driver_exclusions(tmp_path: Path) -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_market(periods=450, seed=7)
    # Introduce a NaN flow on the last day to verify NaN exclusion in drivers
    last_d = index_df["trade_date"].iloc[-1]
    flows_df.loc[flows_df["trade_date"] >= index_df["trade_date"].iloc[-10], "fii_net"] = np.nan

    store = FakeNiftyStore()
    row = predict_nifty_for_ds(
        last_d.isoformat(),
        store=store,
        index_df=index_df,
        panel=panel,
        flows_df=flows_df,
        macro_df=macro_df,
        models_dir=tmp_path,
    )
    assert row["direction"] in ("UP", "DOWN")
    assert 0.0 <= row["prob_up"] <= 1.0
    assert row["prob_std"] >= 0.0
    assert 0.5 <= row["confidence"] <= 1.0

    driver_names = [d["feature"] for d in row["drivers"]["top_drivers"]]
    assert len(driver_names) <= 3
    assert "day_of_week" not in driver_names
    assert "fii_z_5d" not in driver_names

    fetched = store.get_latest_nifty_prediction(last_d)
    assert len(fetched) == 1
    assert fetched.iloc[0]["direction"] == row["direction"]
    assert float(fetched.iloc[0]["prob_std"]) == pytest.approx(row["prob_std"])


def test_predict_nifty_refuses_when_t_minus_1_missing(tmp_path: Path) -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_market(periods=120, seed=9)
    # Ask for a date far in the future where T-1 NIFTY data is missing
    with pytest.raises(ValueError, match="Missing T-1 NIFTY data"):
        predict_nifty_for_ds(
            "2026-12-31",
            store=FakeNiftyStore(),
            index_df=index_df,
            panel=panel,
            flows_df=flows_df,
            macro_df=macro_df,
            models_dir=tmp_path,
        )


def test_shap_drivers_exclude_nan_and_calendar() -> None:
    index_df, panel, flows_df, macro_df = _make_synthetic_market(periods=180, seed=11)
    dataset_df = assemble_nifty_dataset(index_df, panel, flows_df, macro_df)
    clfs = fit_xgb_ensemble(dataset_df.iloc[:-1], NIFTY_FEATURE_COLUMNS)

    x_row = dataset_df.iloc[[-1]][NIFTY_FEATURE_COLUMNS].copy()
    x_row["spx_ret_1d"] = np.nan
    drivers = compute_shap_drivers_for_row(clfs, x_row, NIFTY_FEATURE_COLUMNS, top_k=3)
    names = [d["feature"] for d in drivers["top_drivers"]]
    assert "day_of_week" not in names
    assert "spx_ret_1d" not in names
    assert len(names) == 3
