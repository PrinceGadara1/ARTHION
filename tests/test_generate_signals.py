"""
tests/test_generate_signals.py

End-to-end synthetic tests (with a fake store) and DB integration check
for Step 2.3-S9 (`src/signals/generate_signals.py`, `src/signals/model_store.py`).
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.signals.generate_signals import generate_for_date


class _FakeStore:
    """In-memory fake DataStore supporting idempotent upsert_signals."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, date, int], dict] = {}

    def get_fii_dii(self, start=None, end=None) -> pd.DataFrame:
        return pd.DataFrame(columns=["trade_date", "fii_net", "dii_net"])

    def upsert_signals(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        for rec in df.to_dict(orient="records"):
            key = (str(rec["symbol"]), pd.Timestamp(rec["trade_date"]).date(), int(rec["horizon_days"]))
            self.rows[key] = rec
        return len(df)

    def get_latest_signals(self, symbol: str | None = None) -> pd.DataFrame:
        df = pd.DataFrame(list(self.rows.values()))
        if df.empty or symbol is None:
            return df
        return df.loc[df["symbol"] == symbol.strip().upper()].reset_index(drop=True)

    def close(self) -> None:
        pass


def _make_synthetic_market_data(
    end_date: date = date(2026, 12, 4),
    n_days: int = 340,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    dates = pd.bdate_range(end=end_date, periods=n_days).date.tolist()

    idx_rets = rng.normal(0.0005, 0.012, size=n_days)
    idx_close = 20000.0 * np.cumprod(1.0 + idx_rets)
    index_df = pd.DataFrame({"trade_date": dates, "close": idx_close})

    panel_rows = []
    for sym, beta in (("RELIANCE", 1.1), ("TCS", 0.9), ("INFY", 1.2)):
        rets = beta * idx_rets + rng.normal(0.0, 0.018, size=n_days)
        close = 1500.0 * np.cumprod(1.0 + rets)
        for d, c in zip(dates, close):
            panel_rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "open": float(c * 0.995),
                    "high": float(c * 1.01),
                    "low": float(c * 0.99),
                    "close": float(c),
                    "volume": 1_000_000,
                    "vwap": float(c),
                }
            )

    # Also include one warm-up-short symbol at end_date that lacks 200-day features
    for d in dates[-15:]:
        panel_rows.append(
            {
                "symbol": "NEWCO",
                "trade_date": d,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 100_000,
                "vwap": 100.5,
            }
        )

    panel = pd.DataFrame(panel_rows).set_index(["symbol", "trade_date"]).sort_index()
    flows_df = pd.DataFrame(columns=["trade_date", "fii_net", "dii_net"])
    sent_df = pd.DataFrame(columns=["symbol", "trade_date", "finbert_score", "n_articles"])
    return panel, index_df, flows_df, sent_df


def _write_tiny_params(path: Path) -> None:
    payload = {
        "params": {
            "num_leaves": 7,
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 25,
            "min_child_samples": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.5,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_generate_for_date_end_to_end_and_idempotent(tmp_path: Path) -> None:
    ds = "2026-12-04"
    panel, index_df, flows_df, sent_df = _make_synthetic_market_data(end_date=date.fromisoformat(ds))
    params_path = tmp_path / "best_params.json"
    models_dir = tmp_path / "models_signals"
    _write_tiny_params(params_path)

    fake_store = _FakeStore()

    res1 = generate_for_date(
        ds,
        store=fake_store,
        models_dir=models_dir,
        params_path=params_path,
        panel=panel,
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sent_df,
    )
    assert not res1["skipped"]
    assert res1["retrained"] is True
    assert "NEWCO" in res1["skipped_symbols"]

    df = res1["signals"]
    expected_cols = {
        "symbol",
        "trade_date",
        "horizon_days",
        "signal",
        "confidence",
        "p_sell",
        "p_hold",
        "p_buy",
        "risk_score",
        "risk_rating",
        "drivers",
        "explanation",
        "model_version",
    }
    assert expected_cols.issubset(set(df.columns))
    assert set(df["symbol"]) == {"RELIANCE", "TCS", "INFY"}
    assert set(df["signal"]).issubset({"BUY", "HOLD", "SELL"})
    assert set(df["risk_rating"]).issubset({"Low", "Medium", "High", "Unknown"})

    prob_sums = df["p_sell"] + df["p_hold"] + df["p_buy"]
    assert np.allclose(prob_sums.to_numpy(dtype=float), 1.0, atol=1e-9)

    prob_col_by_sig = {"SELL": "p_sell", "HOLD": "p_hold", "BUY": "p_buy"}
    chosen_probs = np.array([df.loc[idx, prob_col_by_sig[df.loc[idx, "signal"]]] for idx in df.index], dtype=float)
    assert np.allclose(df["confidence"].to_numpy(dtype=float), chosen_probs, atol=1e-9)

    # Verify bundle metadata persists calibration_method, train_priors, and temperature
    saved_metas = list(models_dir.glob("*/metadata.json"))
    assert len(saved_metas) == 1
    meta_json = json.loads(saved_metas[0].read_text(encoding="utf-8"))
    assert meta_json["calibration_method"] == settings.SIGNAL_CALIBRATION
    if settings.SIGNAL_CALIBRATION == "prior_temp":
        assert len(meta_json["train_priors"]) == 3
        assert np.isclose(sum(meta_json["train_priors"]), 1.0, atol=1e-9)
        assert 0.5 <= float(meta_json["temperature"]) <= 5.0

    for row in df.to_dict(orient="records"):
        assert isinstance(row["drivers"], list) and len(row["drivers"]) == 3
        assert isinstance(row["explanation"], str) and row["signal"] in row["explanation"]

    count_after_first = len(fake_store.rows)
    assert count_after_first == 3

    # Second run on same ds must reuse saved model and keep store row count unchanged
    res2 = generate_for_date(
        ds,
        store=fake_store,
        models_dir=models_dir,
        params_path=params_path,
        panel=panel,
        index_df=index_df,
        flows_df=flows_df,
        sentiment_df=sent_df,
    )
    assert res2["retrained"] is False
    assert len(fake_store.rows) == count_after_first


def test_generate_for_date_rejects_sunday_and_missing_params(tmp_path: Path) -> None:
    fake_store = _FakeStore()
    params_path = tmp_path / "best_params.json"
    _write_tiny_params(params_path)

    with pytest.raises(ValueError, match="non-trading day"):
        generate_for_date("2026-12-06", store=fake_store, params_path=params_path)
    assert len(fake_store.rows) == 0

    with pytest.raises(FileNotFoundError, match="tune"):
        generate_for_date(
            "2026-12-04",
            store=fake_store,
            params_path=tmp_path / "missing_params.json",
        )


@pytest.mark.integration
def test_datastore_upsert_and_get_latest_signals_roundtrip() -> None:
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError
    from src.database.data_store import DataStore

    test_sym = "__SIGTEST__"
    sample = pd.DataFrame(
        [
            {
                "symbol": test_sym,
                "trade_date": date(2026, 12, 4),
                "horizon_days": 5,
                "signal": "HOLD",
                "confidence": 0.55,
                "p_sell": 0.20,
                "p_hold": 0.55,
                "p_buy": 0.25,
                "risk_score": 42.5,
                "risk_rating": "Medium",
                "drivers": [{"feature": "vol_20d", "value": 0.01, "shap": 0.1, "share_pct": 30.0, "direction": "positive"}],
                "explanation": "Synthetic integration check.",
                "model_version": "test_v1",
            }
        ]
    )

    try:
        store = DataStore()
    except (OperationalError, OSError) as exc:
        pytest.skip(f"Database unreachable: {exc}")

    with store:
        try:
            with store._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except (OperationalError, OSError) as exc:
            pytest.skip(f"Database unreachable: {exc}")

        try:
            n1 = store.upsert_signals(sample)
            n2 = store.upsert_signals(sample)
            assert n1 == 1 and n2 == 1
            got = store.get_latest_signals(symbol=test_sym)
            assert len(got) == 1
            assert got.iloc[0]["signal"] == "HOLD"
            assert got.iloc[0]["risk_rating"] == "Medium"
        finally:
            with store._engine.begin() as conn:
                conn.execute(text("DELETE FROM trading_signals WHERE symbol = :s"), {"s": test_sym})
