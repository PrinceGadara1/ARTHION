"""
tests/test_lstm_data.py

Synthetic, offline unit tests for Step 2.2-S6 (src/forecasting/lstm_data.py):
- Output shapes, DataLoader batching, and lazy storage (no N x SEQ_LEN x F materialisation)
- No cross-symbol sequence windows
- Last timestep x[-1] equals the feature row at t
- Future-perturbation invariance
- PerStockScaler stats come strictly from train rows (+ JSON save/load)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from config import settings
from src.forecasting.features import (
    FEATURE_COLUMNS,
    align_features_and_targets,
    make_targets,
)
from src.forecasting.lstm_data import (
    LSTM_FEATURE_COLUMNS,
    SCALE_FREE_OHLCV_COLUMNS,
    PerStockScaler,
    SeqDataset,
    build_lstm_features,
)


def _make_synthetic_panel(
    symbols: tuple[str, ...] = ("RELIANCE", "TCS", "INFY"),
    n_days: int = 160,
    seed: int = settings.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic synthetic OHLCV panel and NIFTY index series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    rows: list[dict[str, object]] = []
    for idx, sym in enumerate(symbols):
        base_price = 500.0 * (idx + 1)
        log_rets = rng.normal(0.0004, 0.012, size=n_days)
        closes = base_price * np.exp(np.cumsum(log_rets))
        vols = rng.integers(100_000 * (idx + 1), 1_000_000 * (idx + 1), size=n_days).astype(float)

        for d, c, v in zip(dates, closes, vols):
            spread = abs(rng.normal(0.0, 0.005)) + 0.001
            open_p = c * (1.0 + rng.normal(0.0, 0.003))
            high_p = max(open_p, c) * (1.0 + spread)
            low_p = min(open_p, c) * (1.0 - spread)
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d.date(),
                    "open": float(open_p),
                    "high": float(high_p),
                    "low": float(low_p),
                    "close": float(c),
                    "volume": float(v),
                }
            )

    idx_closes = 18000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, size=n_days)))
    index_df = pd.DataFrame(
        {
            "trade_date": [d.date() for d in dates],
            "close": idx_closes.astype(float),
        }
    )
    return pd.DataFrame(rows), index_df


def test_shapes_lazy_storage_and_scale_free_columns() -> None:
    panel, index_df = _make_synthetic_panel(symbols=("RELIANCE", "TCS"), n_days=150)

    X = build_lstm_features(panel, index_df=index_df)
    y = make_targets(panel)
    X_al, y_al = align_features_and_targets(X, y)

    assert list(X_al.columns) == LSTM_FEATURE_COLUMNS
    assert len(LSTM_FEATURE_COLUMNS) == len(SCALE_FREE_OHLCV_COLUMNS) + len(FEATURE_COLUMNS)

    # Scale-free check: multiplying one symbol's OHLC and volume by 10x leaves
    # scale-free OHLCV log ratios invariant.
    panel_scaled = panel.copy()
    mask_rel = panel_scaled["symbol"] == "RELIANCE"
    for col in ("open", "high", "low", "close", "volume"):
        panel_scaled.loc[mask_rel, col] *= 10.0
    X_scaled_input = build_lstm_features(panel_scaled, index_df=index_df)
    np.testing.assert_allclose(
        X.loc["RELIANCE", SCALE_FREE_OHLCV_COLUMNS].to_numpy(),
        X_scaled_input.loc["RELIANCE", SCALE_FREE_OHLCV_COLUMNS].to_numpy(),
        atol=1e-12,
    )

    seq_len = settings.SEQ_LEN
    scaler = PerStockScaler().fit(X_al)
    X_norm = scaler.transform(X_al)

    ds = SeqDataset(X_norm, y_al, seq_len=seq_len)
    counts = X_norm.groupby(level="symbol").size()
    expected_len = sum(max(0, int(c) - seq_len + 1) for c in counts)
    assert len(ds) == expected_len
    assert len(ds) > 0

    # Lazy check: stored per-symbol tensors only hold T_s x F elements, never N x seq_len x F.
    stored_elements = sum(t.numel() for t in ds._symbol_features)
    assert stored_elements == len(X_norm) * len(LSTM_FEATURE_COLUMNS)
    assert stored_elements < len(ds) * seq_len * len(LSTM_FEATURE_COLUMNS)

    x0, y_up0, y_ret0 = ds[0]
    assert x0.shape == (seq_len, len(LSTM_FEATURE_COLUMNS))
    assert x0.dtype == torch.float32
    assert y_up0.shape == () and y_up0.dtype == torch.float32
    assert y_ret0.shape == () and y_ret0.dtype == torch.float32
    assert torch.isfinite(x0).all()

    batch_x, batch_up, batch_ret = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    assert batch_x.shape == (8, seq_len, len(LSTM_FEATURE_COLUMNS))
    assert batch_up.shape == (8,)
    assert batch_ret.shape == (8,)


def test_no_cross_symbol_windows() -> None:
    seq_len = 10
    dates_a = pd.bdate_range("2023-01-02", periods=25)
    dates_b = pd.bdate_range("2023-01-02", periods=20)
    dates_c = pd.bdate_range("2023-01-02", periods=seq_len - 1)  # too short -> 0 windows

    rows_x = []
    rows_y = []
    # Distinct per-symbol feature values (+100..+124 for AAA, -200..-181 for BBB)
    for i, d in enumerate(dates_a):
        rows_x.append({"symbol": "AAA", "trade_date": d.date(), "f1": 100.0 + i, "f2": 1.0})
        rows_y.append({"symbol": "AAA", "trade_date": d.date(), "target_up": 1.0, "target_ret_next": 0.01})
    for i, d in enumerate(dates_b):
        rows_x.append({"symbol": "BBB", "trade_date": d.date(), "f1": -200.0 + i, "f2": -1.0})
        rows_y.append({"symbol": "BBB", "trade_date": d.date(), "target_up": 0.0, "target_ret_next": -0.01})
    for i, d in enumerate(dates_c):
        rows_x.append({"symbol": "CCC", "trade_date": d.date(), "f1": 500.0 + i, "f2": 5.0})
        rows_y.append({"symbol": "CCC", "trade_date": d.date(), "target_up": 1.0, "target_ret_next": 0.02})

    X_df = pd.DataFrame(rows_x).set_index(["symbol", "trade_date"]).sort_index()
    y_df = pd.DataFrame(rows_y).set_index(["symbol", "trade_date"]).sort_index()

    ds = SeqDataset(X_df, y_df, seq_len=seq_len)

    expected_windows = (len(dates_a) - seq_len + 1) + (len(dates_b) - seq_len + 1) + 0
    assert len(ds) == expected_windows
    assert "CCC" not in ds.symbols

    for idx in range(len(ds)):
        x, y_up, _ = ds[idx]
        sym, _ = ds.get_sample_meta(idx)
        if sym == "AAA":
            assert torch.all(x[:, 0] >= 100.0)
            assert torch.all(x[:, 1] == 1.0)
            assert y_up.item() == 1.0
        elif sym == "BBB":
            assert torch.all(x[:, 0] <= -180.0)
            assert torch.all(x[:, 1] == -1.0)
            assert y_up.item() == 0.0
        else:
            pytest.fail(f"Unexpected symbol in dataset: {sym}")


def test_last_timestep_equals_feature_row_at_t() -> None:
    panel, index_df = _make_synthetic_panel(symbols=("RELIANCE", "TCS"), n_days=140)
    X = build_lstm_features(panel, index_df=index_df)
    y = make_targets(panel)
    X_al, y_al = align_features_and_targets(X, y)

    seq_len = settings.SEQ_LEN
    scaler = PerStockScaler().fit(X_al)
    X_norm = scaler.transform(X_al)
    ds = SeqDataset(X_norm, y_al, seq_len=seq_len)

    check_indices = [0, 1, len(ds) // 2, len(ds) - 2, len(ds) - 1]
    for idx in check_indices:
        x, y_up, y_ret = ds[idx]
        sym, td = ds.get_sample_meta(idx)

        sym_features = X_norm.loc[sym].sort_index()
        pos_t = sym_features.index.get_loc(td)
        assert pos_t >= seq_len - 1

        expected_last = torch.tensor(sym_features.iloc[pos_t].to_numpy(), dtype=torch.float32)
        expected_first = torch.tensor(
            sym_features.iloc[pos_t - seq_len + 1].to_numpy(), dtype=torch.float32
        )
        assert torch.allclose(x[-1], expected_last, atol=1e-6)
        assert torch.allclose(x[0], expected_first, atol=1e-6)

        assert y_up.item() == pytest.approx(float(y_al.loc[(sym, td), "target_up"]), abs=1e-6)
        assert y_ret.item() == pytest.approx(float(y_al.loc[(sym, td), "target_ret_next"]), abs=1e-6)


def test_future_perturbation_invariance() -> None:
    panel, index_df = _make_synthetic_panel(symbols=("RELIANCE", "TCS"), n_days=160)
    all_dates = sorted(panel["trade_date"].unique())
    cutoff_t = all_dates[110]
    train_cutoff = all_dates[85]

    panel_fut = panel.copy()
    fut_mask = panel_fut["trade_date"] > cutoff_t
    panel_fut.loc[fut_mask, ["open", "high", "low", "close"]] *= 3.5
    panel_fut.loc[fut_mask, "volume"] *= 7.0

    index_fut = index_df.copy()
    index_fut.loc[index_fut["trade_date"] > cutoff_t, "close"] *= 2.5

    X_orig = build_lstm_features(panel, index_df=index_df)
    X_pert = build_lstm_features(panel_fut, index_df=index_fut)

    le_orig = X_orig.loc[X_orig.index.get_level_values("trade_date") <= cutoff_t]
    le_pert = X_pert.loc[X_pert.index.get_level_values("trade_date") <= cutoff_t]

    assert le_orig.index.equals(le_pert.index)
    np.testing.assert_allclose(le_orig.to_numpy(), le_pert.to_numpy(), atol=1e-12)

    # Scaling fitted on train <= train_cutoff and windows ending <= cutoff_t must also match.
    y_orig = make_targets(panel)
    y_pert = make_targets(panel_fut)

    train_orig = le_orig.loc[le_orig.index.get_level_values("trade_date") <= train_cutoff]
    train_pert = le_pert.loc[le_pert.index.get_level_values("trade_date") <= train_cutoff]

    s_orig = PerStockScaler().fit(train_orig)
    s_pert = PerStockScaler().fit(train_pert)

    # Note: target at cutoff_t uses close_{cutoff_t + 1}, so evaluate windows ending < cutoff_t.
    strict_past_dates = [d for d in all_dates if d < cutoff_t]
    ds_orig = SeqDataset(
        s_orig.transform(le_orig),
        y_orig,
        seq_len=15,
        valid_dates=strict_past_dates,
    )
    ds_pert = SeqDataset(
        s_pert.transform(le_pert),
        y_pert,
        seq_len=15,
        valid_dates=strict_past_dates,
    )
    assert len(ds_orig) == len(ds_pert) > 0
    for i in range(len(ds_orig)):
        x1, u1, r1 = ds_orig[i]
        x2, u2, r2 = ds_pert[i]
        assert torch.allclose(x1, x2, atol=1e-6)
        assert torch.allclose(u1, u2, atol=1e-6)
        assert torch.allclose(r1, r2, atol=1e-6)


def test_scaler_stats_come_from_train_only_and_save_load(tmp_path) -> None:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    dates = pd.bdate_range("2022-01-03", periods=100)
    train_dates = [d.date() for d in dates[:70]]
    test_dates = [d.date() for d in dates[70:]]

    rows = []
    for sym, offset in (("RELIANCE", 0.0), ("TCS", 5.0)):
        for d in train_dates:
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "f_a": offset + rng.normal(0.0, 1.0),
                    "f_b": offset - 2.0 + rng.normal(0.0, 0.5),
                }
            )
        # Deliberate strong regime shift in test rows (+20 mean, 4x std).
        for d in test_dates:
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d,
                    "f_a": offset + 20.0 + rng.normal(0.0, 4.0),
                    "f_b": offset + 18.0 + rng.normal(0.0, 2.0),
                }
            )

    full_df = pd.DataFrame(rows).set_index(["symbol", "trade_date"]).sort_index()
    dt_level = full_df.index.get_level_values("trade_date")
    train_df = full_df.loc[dt_level <= train_dates[-1]]
    test_df = full_df.loc[dt_level > train_dates[-1]]

    scaler = PerStockScaler().fit(train_df)

    for sym in ("RELIANCE", "TCS"):
        expected_mean = train_df.loc[sym].to_numpy(dtype=np.float64).mean(axis=0)
        expected_std = train_df.loc[sym].to_numpy(dtype=np.float64).std(axis=0, ddof=0)
        got_mean, got_std = scaler.get_stats(sym)
        np.testing.assert_allclose(got_mean, expected_mean, atol=1e-12)
        np.testing.assert_allclose(got_std, expected_std, atol=1e-12)

        # Verify stats differ substantially from fitting on all rows.
        all_mean = full_df.loc[sym].to_numpy(dtype=np.float64).mean(axis=0)
        assert not np.allclose(got_mean, all_mean)

    # Train rows are ~N(0, 1); shifted test rows preserve their shift relative to train.
    train_scaled = scaler.transform(train_df)
    test_scaled = scaler.transform(test_df)
    for sym in ("RELIANCE", "TCS"):
        np.testing.assert_allclose(train_scaled.loc[sym].mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(train_scaled.loc[sym].std(axis=0, ddof=0), 1.0, atol=1e-12)
        assert np.all(test_scaled.loc[sym].mean(axis=0).to_numpy() > 10.0)

    # State save / load round-trip preserves exact stats and transformed outputs.
    state_path = tmp_path / "per_stock_scaler.json"
    scaler.save(state_path)
    loaded = PerStockScaler.load(state_path)
    assert loaded.symbols == scaler.symbols
    assert loaded.feature_cols == scaler.feature_cols
    pd.testing.assert_frame_equal(loaded.transform(test_df), test_scaled)
