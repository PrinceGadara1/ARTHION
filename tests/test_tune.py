"""
tests/test_tune.py

Unit tests for Step 2.3-S5 Optuna hyperparameter tuning (`src/signals/tune.py`).
"""

from __future__ import annotations

from datetime import date
import json

import numpy as np
import pandas as pd

from config import settings
from src.signals import tune as tune_mod
from src.signals.features_signal import SIGNAL_FEATURE_COLUMNS


def _make_synthetic_dataset(
    tune_end: date = date(2021, 12, 31),
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Build a tiny synthetic (X, meta) dataset with:
      - 32 business days whose 5-bd label_end_date <= tune_end
      - 3 boundary business days with trade_date <= tune_end but label_end_date > tune_end
      - 5 post-tune_end business days with trade_date > tune_end
    """
    rng = np.random.default_rng(settings.RANDOM_SEED)
    symbols = ["AAA", "BBB"]

    all_bdays = pd.bdate_range(end="2022-01-14", periods=45).date
    # Pick 40 dates: 32 strictly within tune_end (with 5-bd label_end <= tune_end),
    # 3 right before tune_end whose +5bd crosses tune_end, and 5 after tune_end.
    pre_bdays = [d for d in all_bdays if d <= tune_end]
    post_bdays = [d for d in all_bdays if d > tune_end]
    assert len(pre_bdays) >= 35 and len(post_bdays) >= 5

    dates_used = pre_bdays[-35:] + post_bdays[:5]
    # Build label_end_date = +5 bdays in all_bdays
    bday_pos = {d: i for i, d in enumerate(all_bdays)}

    rows_idx: list[tuple[str, date]] = []
    meta_rows: list[dict[str, object]] = []
    expected_valid = 0

    for d in dates_used:
        pos = bday_pos[d]
        label_end = all_bdays[min(pos + 5, len(all_bdays) - 1)]
        if d <= tune_end and label_end <= tune_end:
            expected_valid += len(symbols)
        for sym in symbols:
            rows_idx.append((sym, d))
            cls = int(rng.choice([0, 1, 2], p=[0.25, 0.5, 0.25]))
            meta_rows.append(
                {
                    "fwd_ret_5d": float(rng.normal(0.0, 0.02)),
                    "label_end_date": label_end,
                    "signal_class": cls,
                }
            )

    idx = pd.MultiIndex.from_tuples(rows_idx, names=["symbol", "trade_date"])
    X = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(idx), len(SIGNAL_FEATURE_COLUMNS))),
        index=idx,
        columns=SIGNAL_FEATURE_COLUMNS,
    )
    meta = pd.DataFrame(meta_rows, index=idx)
    return X, meta, expected_valid


def test_run_tuning_writes_json_and_excludes_rows_after_tune_end(tmp_path, monkeypatch) -> None:
    tune_end = date(2021, 12, 31)
    X, meta, expected_valid = _make_synthetic_dataset(tune_end=tune_end)

    observed_max_label_end: list[date] = []
    observed_max_trade_date: list[date] = []
    orig_fit = tune_mod.fit_lgbm

    def spy_fit_lgbm(X_tr, y_tr, **kwargs):
        label_ends = pd.to_datetime(meta.loc[X_tr.index, "label_end_date"]).dt.date
        trade_dates = pd.to_datetime(X_tr.index.get_level_values("trade_date")).date
        observed_max_label_end.append(max(label_ends))
        observed_max_trade_date.append(max(trade_dates))
        assert (label_ends <= tune_end).all()
        assert (trade_dates <= tune_end).all()
        return orig_fit(X_tr, y_tr, **kwargs)

    monkeypatch.setattr(tune_mod, "fit_lgbm", spy_fit_lgbm)

    result = tune_mod.run_tuning(
        X,
        meta,
        n_trials=3,
        n_folds=settings.OPTUNA_N_FOLDS,
        embargo=settings.SIGNAL_GAP_DAYS,
        seed=settings.RANDOM_SEED,
        tune_end=tune_end,
        output_dir=tmp_path,
    )

    json_path = tmp_path / "best_params.json"
    md_path = tmp_path / "tuning.md"
    assert json_path.exists()
    assert md_path.exists()

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["n_trials"] == 3
    assert saved["seed"] == settings.RANDOM_SEED
    assert saved["tune_end"] == str(tune_end)
    assert saved["n_rows_used"] == expected_valid
    assert saved["max_label_end_date_used"] <= str(tune_end)
    assert saved["max_trade_date_used"] <= str(tune_end)
    assert len(saved["fold_scores"]) == settings.OPTUNA_N_FOLDS
    assert "date" in saved and saved["date"]
    assert set(saved["params"].keys()) == {
        "num_leaves",
        "max_depth",
        "learning_rate",
        "n_estimators",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
    }

    assert len(observed_max_label_end) > 0
    assert max(observed_max_label_end) <= tune_end
    assert max(observed_max_trade_date) <= tune_end
    assert result["best_mean_macro_f1"] == saved["best_mean_macro_f1"]
