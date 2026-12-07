# Step 2.2-S9: Model Comparison & Trading Simulation Report

## Auto-Generated Findings
- **Test (2022-2024) — XGBoost**: 51.67% [50.18%, 53.11%] (95% CI lies strictly above 0.50; +0.21% vs Always-Up 51.46%).
- **Test (2022-2024) — PriceLSTM**: 50.30% [49.23%, 51.35%] (95% CI includes 0.50: not distinguishable from coin-flip chance; -1.16% vs Always-Up 51.46%).
- **Test (2022-2024) — Persistence**: 49.28% [48.33%, 50.18%] (95% CI includes 0.50: not distinguishable from coin-flip chance; -2.18% vs Always-Up 51.46%).
- **Holdout (2025-latest) — XGBoost**: 49.23% [47.26%, 51.30%] (95% CI includes 0.50: not distinguishable from coin-flip chance; +0.03% vs Always-Up 49.20%).
- **Holdout (2025-latest) — PriceLSTM**: 49.86% [48.54%, 51.25%] (95% CI includes 0.50: not distinguishable from coin-flip chance; +0.66% vs Always-Up 49.20%).
- **Holdout (2025-latest) — Persistence**: 48.77% [47.55%, 49.95%] (95% CI lies strictly below 0.50; -0.43% vs Always-Up 49.20%).
- **Regime shift (XGBoost)**: Test 51.67% -> Holdout 49.23% (-2.45%).
- **Regime shift (PriceLSTM)**: Test 50.30% -> Holdout 49.86% (-0.45%).
- **Test (2022-2024) — XGB Top-10 (Net)**: gross 19.20% -> net -15.12% (cost drag 34.32%/yr at 10 bps/side; -30.82% vs EW-50 15.70%, -25.78% vs NIFTY 10.66%; Net Sharpe -1.34, MaxDD -43.38%).
- **Test (2022-2024) — LSTM Top-10 (Net)**: gross 21.62% -> net 4.63% (cost drag 16.98%/yr at 10 bps/side; -11.06% vs EW-50 15.70%, -6.02% vs NIFTY 10.66%; Net Sharpe -0.08, MaxDD -20.96%).
- **Holdout (2025-latest) — XGB Top-10 (Net)**: gross 9.21% -> net -16.73% (cost drag 25.94%/yr at 10 bps/side; -24.45% vs EW-50 7.72%, -21.88% vs NIFTY 5.15%; Net Sharpe -1.40, MaxDD -36.91%).
- **Holdout (2025-latest) — LSTM Top-10 (Net)**: gross 13.69% -> net -1.50% (cost drag 15.20%/yr at 10 bps/side; -9.23% vs EW-50 7.72%, -6.65% vs NIFTY 5.15%; Net Sharpe -0.46, MaxDD -19.57%).
- **Sentiment Era**: `preds_xgb_sent_era.csv` was not found; run `python -m src.forecasting.run_multisignal` to include era-only sentiment results.

## Trading Simulation Assumptions
- **Rule**: Each trading day rank stocks by `prob_up` descending, go long top-10 equal-weight (`1/10` each), hold 1 trading day.
- **Cost model**: `COST_BPS_PER_SIDE = 10.0` bps (`0.00100` per unit weight traded), applied to daily one-way turnover `sum_i |w_{t,i} - w_{t-1,i}|` starting from flat cash.
- **Benchmarks**: Equal-weight universe buy-and-hold and `nifty50_index.csv` buy-and-hold over the exact same aligned dates.

## Test (2022-2024) — Aligned Forecast Metrics
| Model | N | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2022 | 2023 | 2024 |
|---|---:|---|---:|---:|---:|---:|---: | ---: | ---:|
| Always-Up | 35453 | 51.46% [49.92%, 53.06%] | 51.46% | 100.00% | — | — | 51.33% | 52.56% | 50.49% |
| Persistence | 35453 | 49.28% [48.33%, 50.18%] | 50.72% | 50.75% | 21.17 | 44.16 | 49.39% | 49.65% | 48.81% |
| XGBoost | 35453 | 51.67% [50.18%, 53.11%] | 52.27% | 70.16% | 21.23 | 44.17 | 52.30% | 52.26% | 50.46% |
| PriceLSTM | 35453 | 50.30% [49.23%, 51.35%] | 51.66% | 53.26% | 22.65 | 47.10 | 51.70% | 49.59% | 49.61% |

## Test (2022-2024) — Top-10 Trading Simulation
| Strategy | Days | Gross Ann Ret | Net Ann Ret | Gross Sharpe | Net Sharpe | Net Max DD | Mean Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGB Top-10 (Net) | 739 | 19.20% | -15.12% | 0.73 | -1.34 | -43.38% | 134.72% |
| LSTM Top-10 (Net) | 739 | 21.62% | 4.63% | 0.87 | -0.08 | -20.96% | 59.70% |
| EW-50 Buy & Hold | 739 | 15.77% | 15.70% | 0.62 | 0.62 | -15.05% | 0.24% |
| NIFTY 50 Buy & Hold | 739 | 10.69% | 10.66% | 0.30 | 0.29 | -16.47% | 0.14% |

## Holdout (2025-latest) — Aligned Forecast Metrics
| Model | N | Dir Acc (95% Date-Bootstrap CI) | Prec (Up) | Rec (Up) | Price MAE | Price RMSE | 2025 | 2026 |
|---|---:|---|---:|---:|---:|---:|---: | ---:|
| Always-Up | 22536 | 49.20% [47.19%, 51.35%] | 49.20% | 100.00% | — | — | 49.97% | 48.34% |
| Persistence | 22536 | 48.77% [47.55%, 49.95%] | 47.96% | 48.48% | 27.73 | 58.53 | 49.95% | 47.46% |
| XGBoost | 22536 | 49.23% [47.26%, 51.30%] | 49.13% | 90.51% | 27.74 | 58.42 | 50.32% | 48.02% |
| PriceLSTM | 22536 | 49.86% [48.54%, 51.25%] | 49.34% | 71.39% | 29.10 | 60.71 | 49.81% | 49.92% |

## Holdout (2025-latest) — Top-10 Trading Simulation
| Strategy | Days | Gross Ann Ret | Net Ann Ret | Gross Sharpe | Net Sharpe | Net Max DD | Mean Daily Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGB Top-10 (Net) | 473 | 9.21% | -16.73% | 0.19 | -1.40 | -36.91% | 107.57% |
| LSTM Top-10 (Net) | 473 | 13.69% | -1.50% | 0.45 | -0.46 | -19.57% | 56.96% |
| EW-50 Buy & Hold | 473 | 8.26% | 7.72% | 0.14 | 0.10 | -12.61% | 1.97% |
| NIFTY 50 Buy & Hold | 473 | 5.20% | 5.15% | -0.07 | -0.08 | -14.82% | 0.21% |

## Sentiment Era Comparison (`preds_xgb_sent_era.csv`)
- `preds_xgb_sent_era.csv` not present in `reports/forecasting/`; run `python -m src.forecasting.run_multisignal` to populate.

## Visualisations
![Equity Curves](comparison_equity_curves.png)

![Accuracy by Calendar Year](comparison_accuracy_by_year.png)
