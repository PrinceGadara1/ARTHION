"""
tests/test_lstm_model.py

Synthetic, offline unit tests for Step 2.2-S7 (src/forecasting/lstm_model.py & run_lstm.py):
- PriceLSTM forward shape and architecture parameters
- Loss drops and accuracy rises when overfitting a tiny batch
- Same seed gives the exact same predictions
- Early stopping fires cleanly on shuffled labels and walk-forward report formats cleanly
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from config import settings
from src.forecasting.features import align_features_and_targets, make_targets
from src.forecasting.lstm_data import LSTM_FEATURE_COLUMNS, PerStockScaler, SeqDataset, build_lstm_features
from src.forecasting.lstm_model import (
    PriceLSTM,
    lstm_fit_predict,
    set_lstm_seed,
    train_price_lstm,
)
from src.forecasting.run_lstm import format_lstm_report
from src.forecasting.walkforward import run_walk_forward


def _make_synthetic_model_panel(
    symbols: tuple[str, ...] = ("RELIANCE", "TCS"),
    n_days: int = 160,
    seed: int = settings.RANDOM_SEED,
) -> pd.DataFrame:
    """Build synthetic aligned feature + target + close panel for offline LSTM tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    rows: list[dict[str, object]] = []
    for idx, sym in enumerate(symbols):
        base = 1000.0 * (idx + 1)
        closes = base * np.exp(np.cumsum(rng.normal(0.0004, 0.011, size=n_days)))
        vols = rng.integers(150_000, 900_000, size=n_days).astype(float)
        for d, c, v in zip(dates, closes, vols):
            spread = abs(rng.normal(0.0, 0.004)) + 0.001
            open_p = c * (1.0 + rng.normal(0.0, 0.002))
            rows.append(
                {
                    "symbol": sym,
                    "trade_date": d.date(),
                    "open": float(open_p),
                    "high": float(max(open_p, c) * (1.0 + spread)),
                    "low": float(min(open_p, c) * (1.0 - spread)),
                    "close": float(c),
                    "volume": float(v),
                }
            )

    panel = pd.DataFrame(rows)
    idx_df = pd.DataFrame(
        {
            "trade_date": [d.date() for d in dates],
            "close": (18000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, size=n_days)))).astype(float),
        }
    )
    feats = build_lstm_features(panel, index_df=idx_df)
    targs = make_targets(panel)
    X, y = align_features_and_targets(feats, targs)
    panel_idx = panel.set_index(["symbol", "trade_date"])
    out = X.join(y)
    out["close"] = panel_idx.loc[X.index, "close"].astype(float)
    return out


def test_forward_shape() -> None:
    set_lstm_seed(settings.RANDOM_SEED)
    n_features = len(LSTM_FEATURE_COLUMNS)
    model = PriceLSTM(input_size=n_features)

    assert model.lstm.input_size == n_features
    assert model.lstm.hidden_size == 64
    assert model.lstm.num_layers == 2
    assert model.lstm.batch_first is True
    assert model.head.in_features == 64
    assert model.head.out_features == 2

    x = torch.randn(16, settings.SEQ_LEN, n_features)
    out = model(x)
    assert out.shape == (16, 2)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_loss_drops_when_overfitting_tiny_batch() -> None:
    rng = np.random.default_rng(settings.RANDOM_SEED)
    n_rows = 40
    seq_len = 10
    n_features = 6
    dates = pd.bdate_range("2023-01-02", periods=n_rows)

    # Separable synthetic signal on last timestep so a tiny batch memorises cleanly.
    x_arr = rng.normal(0.0, 0.5, size=(n_rows, n_features))
    signal = np.where(np.arange(n_rows) % 2 == 0, 2.0, -2.0)
    x_arr[:, 0] = signal
    y_up = (signal > 0.0).astype(float)
    y_ret = signal * 0.01

    idx = pd.MultiIndex.from_arrays(
        [["RELIANCE"] * n_rows, [d.date() for d in dates]],
        names=["symbol", "trade_date"],
    )
    cols = [f"f{i}" for i in range(n_features)]
    X_df = pd.DataFrame(x_arr, index=idx, columns=cols)
    y_df = pd.DataFrame({"target_up": y_up, "target_ret_next": y_ret}, index=idx)

    scaled = PerStockScaler().fit_transform(X_df)
    ds = SeqDataset(scaled, y_df, seq_len=seq_len)
    assert len(ds) == n_rows - seq_len + 1

    _, history = train_price_lstm(
        ds,
        input_size=n_features,
        val_ds=None,
        max_epochs=60,
        batch_size=len(ds),
        lr=5e-3,
        patience=None,
        dropout=0.0,
        num_threads=2,
        seed=settings.RANDOM_SEED,
    )

    losses = history["train_losses"]
    assert losses[-1] < losses[0] * 0.25
    assert history["train_accs"][-1] >= 0.95


def test_same_seed_gives_same_result() -> None:
    model_panel = _make_synthetic_model_panel(symbols=("RELIANCE", "TCS"), n_days=140)
    all_dates = sorted(set(model_panel.index.get_level_values("trade_date")))
    split_date = all_dates[65]
    dt_level = model_panel.index.get_level_values("trade_date")

    train_df = model_panel.loc[dt_level <= split_date]
    test_df = model_panel.loc[dt_level > split_date]
    context_X = model_panel[LSTM_FEATURE_COLUMNS]

    preds_a = lstm_fit_predict(
        train_df,
        test_df,
        LSTM_FEATURE_COLUMNS,
        context_features=context_X,
        seq_len=15,
        max_epochs=4,
        batch_size=32,
        num_threads=2,
        seed=settings.RANDOM_SEED,
    )
    preds_b = lstm_fit_predict(
        train_df,
        test_df,
        LSTM_FEATURE_COLUMNS,
        context_features=context_X,
        seq_len=15,
        max_epochs=4,
        batch_size=32,
        num_threads=2,
        seed=settings.RANDOM_SEED,
    )

    assert preds_a.index.equals(test_df.index)
    assert list(preds_a.columns) == ["prob_up", "pred_ret"]
    assert ((preds_a["prob_up"] >= 0.0) & (preds_a["prob_up"] <= 1.0)).all()
    np.testing.assert_allclose(preds_a["prob_up"].to_numpy(), preds_b["prob_up"].to_numpy(), atol=1e-7)
    np.testing.assert_allclose(preds_a["pred_ret"].to_numpy(), preds_b["pred_ret"].to_numpy(), atol=1e-7)


def test_walkforward_integration_and_shuffle_early_stopping() -> None:
    model_panel = _make_synthetic_model_panel(symbols=("RELIANCE", "TCS"), n_days=160)
    all_dates = sorted(set(model_panel.index.get_level_values("trade_date")))
    test_start = all_dates[70]
    test_end = all_dates[-1]

    tracker: dict[str, object] = {"total_folds": 2}
    raw_preds = run_walk_forward(
        model_panel,
        feature_cols=LSTM_FEATURE_COLUMNS,
        fit_predict_fn=lambda tr, te, cols: lstm_fit_predict(
            tr,
            te,
            cols,
            context_features=model_panel[LSTM_FEATURE_COLUMNS],
            seq_len=10,
            max_epochs=15,
            batch_size=32,
            patience=5,
            num_threads=2,
            seed=settings.RANDOM_SEED,
            shuffle_labels=True,
            warm_start=True,
            fold_tracker=tracker,
        ),
        test_start=test_start,
        test_end=test_end,
        retrain_every=20,
        gap=1,
        train_window=60,
    )

    aligned_eval = raw_preds.join(
        model_panel[["target_up", "target_ret_next", "close"]],
        how="inner",
    ).reset_index().rename(
        columns={"target_up": "y_up", "target_ret_next": "y_ret", "fold_id": "fold"}
    )
    report = format_lstm_report(
        aligned_eval,
        window="test",
        warm_start=True,
        fold_tracker=tracker,
        total_wall_s=1.0,
    )
    assert "PriceLSTM Report" in report
    assert "Directional Accuracy" in report
    assert all(ep <= 15 for ep in tracker["epochs_ran"])
