# Step 2.2-S7: Pooled PriceLSTM Report (`holdout`)

- **Rows evaluated**: 22536 across 48 symbols, 8 folds
- **Date range**: `2025-01-01` to `2026-12-04`
- **Config**: `seq_len=30`, `max_epochs=15`, `batch_size=512`, `num_threads=6`, `warm_start=False`
- **Runtime**: total wall time `377.20s`, mean best epoch `2.6`

## Headline Metrics
| Metric | Value |
|---|---|
| Directional Accuracy (95% date-bootstrap CI) | **49.86%** [48.52%, 51.25%] |
| Always-Up Baseline Accuracy | 49.20% |
| Edge vs Always-Up | +0.66% |
| Edge vs Coin Flip (50.0%) | -0.14% |
| Up-Class Precision | 49.34% |
| Up-Class Recall | 71.39% |
| Next-Day Close MAE / RMSE | 29.1007 / 60.7147 |
| Next-Day Return MAE / RMSE | 0.011751 / 0.016243 |

## Up-Class Confusion Matrix (`[[TN, FP], [FN, TP]]`)
- `TN=3320`, `FP=8128`, `FN=3172`, `TP=7916`

## Per-Fold Breakdown
| Fold | Rows | Start Date | End Date | Dir Acc | Close MAE |
|---:|---:|---|---|---:|---:|
| 0 | 2784 | 2025-01-01 | 2025-03-26 | 49.10% | 27.6404 |
| 1 | 2880 | 2025-03-27 | 2025-06-25 | 50.83% | 26.7118 |
| 2 | 2878 | 2025-06-26 | 2025-09-19 | 49.72% | 23.9270 |
| 3 | 2880 | 2025-09-22 | 2025-12-17 | 48.44% | 23.9119 |
| 4 | 2880 | 2025-12-18 | 2026-03-18 | 51.15% | 32.9801 |
| 5 | 2831 | 2026-03-19 | 2026-06-19 | 52.53% | 32.6600 |
| 6 | 2879 | 2026-06-22 | 2026-09-16 | 47.83% | 29.2327 |
| 7 | 2524 | 2026-09-17 | 2026-12-04 | 49.21% | 36.6876 |
