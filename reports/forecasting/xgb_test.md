# Step 2.2-S5: Pooled XGBoost Report (`test`)

- **Rows evaluated**: 35463 across 48 symbols, 13 folds
- **Date range**: `2022-01-03` to `2024-12-31`

## Headline Metrics
| Metric | Value |
|---|---|
| Directional Accuracy (95% date-bootstrap CI) | **51.68%** [50.24%, 53.11%] |
| Always-Up Baseline Accuracy | 51.46% |
| Edge vs Always-Up | +0.22% |
| Edge vs Coin Flip (50.0%) | +1.68% |
| Up-Class Precision | 52.27% |
| Up-Class Recall | 70.16% |
| Next-Day Close MAE / RMSE | 21.2335 / 44.1780 |
| Next-Day Return MAE / RMSE | 0.011611 / 0.016534 |

## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)
- `TN=5522`, `FP=11691`, `FN=5445`, `TP=12805`

## Top-10 Features by Mean Gain Importance
![Top-10 Gain Importance](xgb_importance_test.png)

| Rank | Feature | Mean Gain |
|---:|---|---:|
| 1 | `nifty_ret_1d` | 32.7026 |
| 2 | `day_of_week` | 26.5391 |
| 3 | `month` | 23.7352 |
| 4 | `ma20` | 20.4924 |
| 5 | `vol_20d` | 18.8509 |
| 6 | `sector_ret_1d` | 18.5160 |
| 7 | `ma50` | 18.3769 |
| 8 | `rsi_14` | 16.5202 |
| 9 | `ma5` | 16.0624 |
| 10 | `macd` | 15.4783 |

## Per-Fold Breakdown
| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |
|---:|---:|---|---|---:|---:|
| 0 | 2880 | 2022-01-03 | 2022-03-30 | 56.63% | 24.2196 |
| 1 | 2880 | 2022-03-31 | 2022-06-27 | 49.58% | 22.4072 |
| 2 | 2880 | 2022-06-28 | 2022-09-22 | 53.23% | 18.4979 |
| 3 | 2880 | 2022-09-23 | 2022-12-20 | 50.03% | 17.7656 |
| 4 | 2875 | 2022-12-21 | 2023-03-16 | 51.23% | 17.0461 |
| 5 | 2880 | 2023-03-17 | 2023-06-15 | 51.28% | 14.7704 |
| 6 | 2880 | 2023-06-16 | 2023-09-11 | 51.77% | 16.3824 |
| 7 | 2880 | 2023-09-12 | 2023-12-11 | 52.85% | 17.5581 |
| 8 | 2880 | 2023-12-12 | 2024-03-07 | 50.07% | 24.5943 |
| 9 | 2878 | 2024-03-11 | 2024-06-10 | 51.08% | 27.8133 |
| 10 | 2880 | 2024-06-11 | 2024-09-05 | 53.02% | 24.2649 |
| 11 | 2878 | 2024-09-06 | 2024-12-03 | 50.52% | 29.6935 |
| 12 | 912 | 2024-12-04 | 2024-12-31 | 48.03% | 20.5779 |
