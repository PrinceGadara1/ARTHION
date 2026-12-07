# Step 2.2 — Time-Series Price Forecasting

End-to-end daily next-day return (`pred_return`) and direction (`prob_up`) forecasting over NIFTY 50 equities using causal OHLCV features, walk-forward validation (`WF_GAP_DAYS=1`, rolling `WF_TRAIN_WINDOW_DAYS=1000`), and TimescaleDB persistence.

## How to Run Each Script

```bash
# 1. Database migration (creates price_predictions)
alembic upgrade head

# 2. Walk-forward evaluations (test = 2022-2024, holdout = 2025-latest)
python -m src.forecasting.run_xgb --window test
python -m src.forecasting.run_xgb --window holdout
python -m src.forecasting.run_lstm --window test
python -m src.forecasting.run_lstm --window holdout

# 3. Sentiment-era multi-signal XGBoost comparison (requires daily_sentiment rows)
python -m src.forecasting.run_multisignal --retrain-every 20

# 4. Aligned model comparison + Top-10 trading simulation + plots
python -m src.forecasting.compare_models

# 5. Daily production inference & DB upsert for trading date ds (YYYY-MM-DD)
python main.py predict-prices --ds 2026-12-04
```

## Results Summary (from `reports/forecasting/comparison.md`)

### Test Window (`2022-2024`, aligned `N = 35,453` across 739 trading days)

| Model | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2022 | 2023 | 2024 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Always-Up | 51.46% [49.92%, 53.06%] | 51.46% | 100.00% | — | — | 51.33% | 52.56% | 50.49% |
| Persistence | 49.28% [48.33%, 50.18%] | 50.72% | 50.75% | 21.17 | 44.16 | 49.39% | 49.65% | 48.81% |
| XGBoost | 51.67% [50.18%, 53.11%] | 52.27% | 70.16% | 21.23 | 44.17 | 52.30% | 52.26% | 50.46% |
| PriceLSTM | 50.30% [49.23%, 51.35%] | 51.66% | 53.26% | 22.65 | 47.10 | 51.70% | 49.59% | 49.61% |

| Strategy (Top-10 Daily Hold, `10 bps/side`) | Gross Ann Ret | Net Ann Ret | Gross Sharpe | Net Sharpe | Net Max DD | Mean Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|
| XGB Top-10 (Net) | 19.20% | -15.12% | 0.73 | -1.34 | -43.38% | 134.72% |
| LSTM Top-10 (Net) | 21.62% | 4.63% | 0.87 | -0.08 | -20.96% | 59.70% |
| EW-50 Buy & Hold | 15.77% | 15.70% | 0.62 | 0.62 | -15.05% | 0.24% |
| NIFTY 50 Buy & Hold | 10.69% | 10.66% | 0.30 | 0.29 | -16.47% | 0.14% |

### Holdout Window (`2025-latest`, aligned `N = 22,536` across 473 trading days)

| Model | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2025 | 2026 |
|---|---|---:|---:|---:|---:|---:|---:|
| Always-Up | 49.20% [47.19%, 51.35%] | 49.20% | 100.00% | — | — | 49.97% | 48.34% |
| Persistence | 48.77% [47.55%, 49.95%] | 47.96% | 48.48% | 27.73 | 58.53 | 49.95% | 47.46% |
| XGBoost | 49.23% [47.26%, 51.30%] | 49.13% | 90.51% | 27.74 | 58.42 | 50.32% | 48.02% |
| PriceLSTM | 49.86% [48.54%, 51.25%] | 49.34% | 71.39% | 29.10 | 60.71 | 49.81% | 49.92% |

| Strategy (Top-10 Daily Hold, `10 bps/side`) | Gross Ann Ret | Net Ann Ret | Gross Sharpe | Net Sharpe | Net Max DD | Mean Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|
| XGB Top-10 (Net) | 9.21% | -16.73% | 0.19 | -1.40 | -36.91% | 107.57% |
| LSTM Top-10 (Net) | 13.69% | -1.50% | 0.45 | -0.46 | -19.57% | 56.96% |
| EW-50 Buy & Hold | 8.26% | 7.72% | 0.14 | 0.10 | -12.61% | 1.97% |
| NIFTY 50 Buy & Hold | 5.20% | 5.15% | -0.07 | -0.08 | -14.82% | 0.21% |

## Honest Interpretation

- **No reliable next-day directional edge**: On the untouched 2025–2026 holdout, both XGBoost (`49.23% [47.26%, 51.30%]`) and PriceLSTM (`49.86% [48.54%, 51.25%]`) have 95% date-bootstrap confidence intervals spanning `50.0%` and are statistically indistinguishable from Always-Up (`49.20%`) or a coin flip.
- **Regime instability**: XGBoost dropped `-2.45%` from Test (`51.67%`) to Holdout (`49.23%`), reflecting sensitivity to the shift from the 2022–2023 uptrend to flatter/choppy 2025–2026 markets.
- **Turnover kills daily alpha**: Although gross Top-10 returns look competitive (`19–22%` in Test, `9–14%` in Holdout), daily rebalancing incurs `60–135%` one-way turnover; at `10 bps/side`, cost drag (`15–34%/yr`) wipes out gross gains and leaves both ML strategies trailing passive Equal-Weight-50 and NIFTY 50 buy-and-hold.
- **Next practical direction**: Longer holding horizons (5–20d) or turnover penalties/thresholds are needed before any signal can survive realistic Indian equity transaction costs.

## Interfaces for Step 2.3

- **TimescaleDB `price_predictions` table**:
  `(symbol TEXT, trade_date DATE, model_name TEXT, horizon_days INT, prob_up NUMERIC, pred_return NUMERIC, model_version TEXT, created_at TIMESTAMPTZ)` with PK `(symbol, trade_date, model_name, horizon_days)`.
  - `trade_date` is the date features are **as-of**; the prediction applies to the **next** trading day (`horizon_days = 1`).
  - `model_name` values produced by `predict_latest.py`: `"xgb"`, `"lstm"`.
- **Python `DataStore` API** ([src/database/data_store.py](file:///home/darkknight007/Documents/StockX/src/database/data_store.py)):
  - `store.upsert_predictions(df) -> int` (idempotent `ON CONFLICT ... DO UPDATE`).
  - `store.get_latest_predictions(symbol=None, model_name=None) -> pd.DataFrame` (returns latest `trade_date` row per `(symbol, model_name, horizon_days)`).
- **Model Registry** ([src/forecasting/registry.py](file:///home/darkknight007/Documents/StockX/src/forecasting/registry.py)):
  - Artifacts saved under `models/<name>/<version>/` (`clf.json`/`reg.json` for XGB; `model.pt`/`scaler.json` for LSTM) alongside `metadata.json` (`feature_cols`, `train_date_range`, `seed`, `headline_metrics`).
  - `load_latest(name)` restores both model artifact and metadata for downstream serving/UI inspection.
