"""
tests/test_forecasting_registry.py

Offline unit tests (model registry round-trip, trading-day skip, idempotent
prediction generation) and live Postgres integration tests (auto-skipped when
Postgres is unreachable, following tests/test_database_stores.py).
"""

from __future__ import annotations

from datetime import date
import time

import numpy as np
import pandas as pd
import pytest
import torch
from xgboost import XGBClassifier, XGBRegressor

from config import settings
from src.forecasting.lstm_data import PerStockScaler
from src.forecasting.lstm_model import PriceLSTM, set_lstm_seed
from src.forecasting.predict_latest import predict_for_date
from src.forecasting.registry import list_versions, load_latest, save_model


# ============================================================================
# Helpers & DB-test pattern (matching tests/test_database_stores.py)
# ============================================================================

def _postgres_reachable() -> bool:
    """Return True if TimescaleDB is reachable; used to auto-skip integration tests."""
    try:
        from sqlalchemy import text
        from src.database.postgres import get_engine

        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


_pg_skip = pytest.mark.skipif(
    not _postgres_reachable(),
    reason="Postgres not reachable — skipping integration tests",
)
integration = pytest.mark.integration

_TEST_SYM_A = "TEST_REG_A"
_TEST_SYM_B = "TEST_REG_B"


@pytest.fixture(scope="module")
def pg_datastore():
    """Module-scoped DataStore fixture tearing down TEST_% rows in price_predictions."""
    from sqlalchemy import text
    from src.database.data_store import DataStore
    from src.database.postgres import get_engine

    ds = DataStore()
    yield ds

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM price_predictions WHERE symbol LIKE 'TEST_%'"))
    ds.close()


# ============================================================================
# Offline Unit Tests — Model Registry & predict_for_date
# ============================================================================

def test_registry_xgb_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=["f1", "f2", "f3", "f4"])
    y_up = (X["f1"] > 0.0).astype(int)
    y_ret = X["f1"] * 0.01

    clf = XGBClassifier(n_estimators=10, max_depth=2, random_state=settings.RANDOM_SEED)
    clf.fit(X, y_up)
    reg = XGBRegressor(n_estimators=10, max_depth=2, random_state=settings.RANDOM_SEED)
    reg.fit(X, y_ret)

    save_model(
        "xgb",
        "2026-12-03_v1",
        {"clf": clf, "reg": reg},
        feature_cols=list(X.columns),
        train_date_range=("2022-01-01", "2026-12-02"),
        seed=settings.RANDOM_SEED,
        headline_metrics={"acc": 0.52},
        base_dir=tmp_path,
    )
    time.sleep(0.01)
    save_model(
        "xgb",
        "2026-12-04_v2",
        {"clf": clf, "reg": reg},
        feature_cols=list(X.columns),
        train_date_range=("2022-01-01", "2026-12-03"),
        seed=settings.RANDOM_SEED,
        headline_metrics={"acc": 0.53},
        base_dir=tmp_path,
    )

    assert list_versions("xgb", base_dir=tmp_path) == ["2026-12-03_v1", "2026-12-04_v2"]

    loaded = load_latest("xgb", base_dir=tmp_path)
    assert loaded["metadata"]["version"] == "2026-12-04_v2"
    assert loaded["metadata"]["feature_cols"] == ["f1", "f2", "f3", "f4"]
    assert loaded["metadata"]["train_date_range"] == {"start": "2022-01-01", "end": "2026-12-03"}
    assert loaded["metadata"]["seed"] == settings.RANDOM_SEED
    assert loaded["metadata"]["headline_metrics"] == {"acc": 0.53}

    np.testing.assert_allclose(
        loaded["artifact"]["clf"].predict_proba(X)[:, 1],
        clf.predict_proba(X)[:, 1],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        loaded["artifact"]["reg"].predict(X),
        reg.predict(X),
        atol=1e-6,
    )


def test_registry_lstm_roundtrip(tmp_path) -> None:
    set_lstm_seed(settings.RANDOM_SEED)
    model = PriceLSTM(input_size=5, hidden_size=16, num_layers=1, dropout=0.0)
    model.eval()

    df = pd.DataFrame(
        {
            "symbol": ["RELIANCE"] * 10,
            "trade_date": [d.date() for d in pd.bdate_range("2026-01-01", periods=10)],
            "f0": np.linspace(-1.0, 1.0, 10),
            "f1": np.linspace(0.0, 2.0, 10),
            "f2": np.ones(10),
            "f3": np.arange(10, dtype=float),
            "f4": np.sin(np.arange(10, dtype=float)),
        }
    ).set_index(["symbol", "trade_date"])
    scaler = PerStockScaler(["f0", "f1", "f2", "f3", "f4"]).fit(df)

    save_model(
        "lstm",
        "2026-12-04_v1",
        model,
        feature_cols=["f0", "f1", "f2", "f3", "f4"],
        train_date_range=("2026-01-01", "2026-01-14"),
        seed=settings.RANDOM_SEED,
        headline_metrics={"best_val_loss": 0.69},
        scaler=scaler,
        base_dir=tmp_path,
    )

    loaded = load_latest("lstm", base_dir=tmp_path)
    assert loaded["scaler"] is not None
    pd.testing.assert_frame_equal(loaded["scaler"].transform(df), scaler.transform(df))

    x = torch.randn(4, 10, 5)
    with torch.no_grad():
        orig_out = model(x)
        load_out = loaded["artifact"](x)
    assert torch.allclose(orig_out, load_out, atol=1e-6)


def test_predict_for_date_skips_weekend_and_holiday(monkeypatch) -> None:
    # 2026-12-06 is a Sunday
    res_weekend = predict_for_date("2026-12-06")
    assert res_weekend["skipped"] is True
    assert res_weekend["rows_upserted"] == 0

    # Mock a weekday NSE holiday
    monkeypatch.setattr(
        "src.forecasting.predict_latest.NSE_HOLIDAYS",
        frozenset({"2026-12-04"}),
    )
    res_holiday = predict_for_date("2026-12-04")
    assert res_holiday["skipped"] is True
    assert res_holiday["rows_upserted"] == 0


def test_predict_for_date_offline_pipeline(tmp_path) -> None:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    dates = [d.date() for d in pd.bdate_range("2026-04-01", periods=120)]
    ds_str = dates[-1].isoformat()

    rows = []
    for sym, base in (("RELIANCE", 2500.0), ("TCS", 3400.0)):
        closes = base * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(dates))))
        for d, c in zip(dates, closes):
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "open": float(c * 0.999),
                    "high": float(c * 1.005),
                    "low": float(c * 0.995),
                    "close": float(c),
                    "volume": float(rng.integers(100_000, 900_000)),
                }
            )
    panel = pd.DataFrame(rows)
    index_df = pd.DataFrame(
        {
            "trade_date": dates,
            "close": (22000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(dates))))).astype(float),
        }
    )

    class _MemoryStore:
        def __init__(self) -> None:
            self.rows: dict[tuple[str, date, str, int], dict] = {}

        def upsert_predictions(self, df: pd.DataFrame) -> int:
            for rec in df.to_dict(orient="records"):
                key = (rec["symbol"], rec["trade_date"], rec["model_name"], int(rec["horizon_days"]))
                self.rows[key] = rec
            return len(df)

    mem_store = _MemoryStore()
    res1 = predict_for_date(
        ds_str,
        store=mem_store,
        models_dir=tmp_path,
        panel=panel,
        index_df=index_df,
        train_window=60,
        seq_len=15,
        max_epochs=2,
        batch_size=32,
    )
    assert res1["skipped"] is False
    assert res1["rows_upserted"] == 4  # 2 symbols * 2 models (xgb, lstm)
    count_after_first = len(mem_store.rows)

    res2 = predict_for_date(
        ds_str,
        store=mem_store,
        models_dir=tmp_path,
        panel=panel,
        index_df=index_df,
        train_window=60,
        seq_len=15,
        max_epochs=2,
        batch_size=32,
    )
    assert res2["rows_upserted"] == 4
    assert len(mem_store.rows) == count_after_first


# ============================================================================
# Live Postgres Integration Tests — price_predictions Upsert Idempotency
# ============================================================================

@integration
@_pg_skip
class TestPricePredictionsIntegration:
    """Live TimescaleDB tests for DataStore.upsert_predictions & get_latest_predictions."""

    def test_upsert_predictions_idempotent(self, pg_datastore) -> None:
        from sqlalchemy import text
        from src.database.postgres import get_engine

        d1 = date(2026, 12, 3)
        d2 = date(2026, 12, 4)
        df_v1 = pd.DataFrame(
            [
                {
                    "symbol": _TEST_SYM_A,
                    "trade_date": d1,
                    "model_name": "xgb",
                    "horizon_days": 1,
                    "prob_up": 0.55,
                    "pred_return": 0.002,
                    "model_version": "v1",
                },
                {
                    "symbol": _TEST_SYM_A,
                    "trade_date": d2,
                    "model_name": "xgb",
                    "horizon_days": 1,
                    "prob_up": 0.61,
                    "pred_return": 0.004,
                    "model_version": "v1",
                },
                {
                    "symbol": _TEST_SYM_B,
                    "trade_date": d2,
                    "model_name": "lstm",
                    "horizon_days": 1,
                    "prob_up": 0.48,
                    "pred_return": -0.001,
                    "model_version": "v1",
                },
            ]
        )

        written_1 = pg_datastore.upsert_predictions(df_v1)
        assert written_1 == 3

        engine = get_engine()
        with engine.connect() as conn:
            cnt_1 = conn.execute(
                text("SELECT COUNT(*) FROM price_predictions WHERE symbol IN (:a, :b)"),
                {"a": _TEST_SYM_A, "b": _TEST_SYM_B},
            ).scalar()
        assert cnt_1 == 3

        # Re-upsert the exact same primary keys with updated prob_up -> row count unchanged
        df_v2 = df_v1.copy()
        df_v2["prob_up"] = [0.56, 0.64, 0.49]
        df_v2["model_version"] = "v2"
        written_2 = pg_datastore.upsert_predictions(df_v2)
        assert written_2 == 3

        with engine.connect() as conn:
            cnt_2 = conn.execute(
                text("SELECT COUNT(*) FROM price_predictions WHERE symbol IN (:a, :b)"),
                {"a": _TEST_SYM_A, "b": _TEST_SYM_B},
            ).scalar()
        assert cnt_2 == 3, "Idempotent upsert must keep row count unchanged"

        latest_a = pg_datastore.get_latest_predictions(symbol=_TEST_SYM_A, model_name="xgb")
        assert len(latest_a) == 1
        assert pd.Timestamp(latest_a["trade_date"].iloc[0]).date() == d2
        assert float(latest_a["prob_up"].iloc[0]) == pytest.approx(0.64)
        assert latest_a["model_version"].iloc[0] == "v2"
