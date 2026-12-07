# Step 2.2-S7: Pooled PriceLSTM Report (`test`)

- **Rows evaluated**: 35453 across 48 symbols, 13 folds
- **Date range**: `2022-01-03` to `2024-12-31`
- **Config**: `seq_len=30`, `max_epochs=15`, `batch_size=512`, `num_threads=6`, `warm_start=False`
- **Runtime**: total wall time `638.12s`, mean best epoch `3.7`

## Headline Metrics
| Metric | Value |
|---|---|
| Directional Accuracy (95% date-bootstrap CI) | **50.30%** [49.22%, 51.38%] |
| Always-Up Baseline Accuracy | 51.46% |
| Edge vs Always-Up | -1.16% |
| Edge vs Coin Flip (50.0%) | +0.30% |
| Up-Class Precision | 51.66% |
| Up-Class Recall | 53.26% |
| Next-Day Close MAE / RMSE | 22.6456 / 47.0959 |
| Next-Day Return MAE / RMSE | 0.012258 / 0.017278 |

## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)
- `TN=8117`, `FP=9092`, `FN=8527`, `TP=9717`

## Per-Fold Breakdown
| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |
|---:|---:|---|---|---:|---:|
| 0 | 2880 | 2022-01-03 | 2022-03-30 | 51.28% | 24.5203 |
| 1 | 2880 | 2022-03-31 | 2022-06-27 | 50.38% | 24.8932 |
| 2 | 2876 | 2022-06-28 | 2022-09-22 | 53.23% | 19.1768 |
| 3 | 2876 | 2022-09-23 | 2022-12-20 | 51.70% | 17.8311 |
| 4 | 2875 | 2022-12-21 | 2023-03-16 | 49.25% | 18.9497 |
| 5 | 2880 | 2023-03-17 | 2023-06-15 | 46.01% | 15.8033 |
| 6 | 2880 | 2023-06-16 | 2023-09-11 | 52.43% | 18.0927 |
| 7 | 2880 | 2023-09-12 | 2023-12-11 | 51.53% | 18.7788 |
| 8 | 2878 | 2023-12-12 | 2024-03-07 | 47.39% | 27.3126 |
| 9 | 2878 | 2024-03-11 | 2024-06-10 | 52.68% | 28.8591 |
| 10 | 2880 | 2024-06-11 | 2024-09-05 | 50.62% | 25.0819 |
| 11 | 2878 | 2024-09-06 | 2024-12-03 | 48.96% | 33.0141 |
| 12 | 912 | 2024-12-04 | 2024-12-31 | 44.52% | 20.8449 |
