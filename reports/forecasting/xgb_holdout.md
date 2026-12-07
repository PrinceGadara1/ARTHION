# Step 2.2-S5: Pooled XGBoost Report (`holdout`)

- **Rows evaluated**: 22820 across 48 symbols, 8 folds
- **Date range**: `2025-01-01` to `2026-12-04`

## Headline Metrics
| Metric | Value |
|---|---|
| Directional Accuracy (95% date-bootstrap CI) | **49.29%** [47.32%, 51.32%] |
| Always-Up Baseline Accuracy | 49.26% |
| Edge vs Always-Up | +0.03% |
| Edge vs Coin Flip (50.0%) | -0.71% |
| Up-Class Precision | 49.20% |
| Up-Class Recall | 90.64% |
| Next-Day Close MAE / RMSE | 27.8307 / 58.6414 |
| Next-Day Return MAE / RMSE | 0.011202 / 0.015598 |

## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)
- `TN=1059`, `FP=10520`, `FN=1052`, `TP=10189`

## Top-10 Features by Mean Gain Importance
![Top-10 Gain Importance](xgb_importance_holdout.png)

| Rank | Feature | Mean Gain |
|---:|---|---:|
| 1 | `nifty_ret_1d` | 40.2382 |
| 2 | `day_of_week` | 29.3751 |
| 3 | `month` | 23.3331 |
| 4 | `ma50` | 22.5308 |
| 5 | `ret_1d` | 19.4106 |
| 6 | `ma20` | 18.6610 |
| 7 | `sector_ret_1d` | 18.3871 |
| 8 | `rsi_14` | 14.1507 |
| 9 | `ma5` | 13.8904 |
| 10 | `macd_hist` | 13.7006 |

## Per-Fold Breakdown
| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |
|---:|---:|---|---|---:|---:|
| 0 | 2878 | 2025-01-01 | 2025-03-26 | 48.78% | 27.4792 |
| 1 | 2880 | 2025-03-27 | 2025-06-25 | 56.04% | 25.8686 |
| 2 | 2880 | 2025-06-26 | 2025-09-19 | 46.98% | 23.0222 |
| 3 | 2880 | 2025-09-22 | 2025-12-17 | 49.83% | 22.0033 |
| 4 | 2880 | 2025-12-18 | 2026-03-17 | 47.50% | 30.9530 |
| 5 | 2876 | 2026-03-18 | 2026-06-17 | 48.26% | 31.8927 |
| 6 | 2878 | 2026-06-18 | 2026-09-10 | 46.87% | 26.8929 |
| 7 | 2668 | 2026-09-11 | 2026-12-04 | 50.11% | 35.0714 |
