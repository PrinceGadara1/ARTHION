# Step 2.3-S6: Multi-Year Out-of-Sample Signal Evaluation Summary

Frozen hyperparameters from `reports/signals/best_params.json`; each year `Y` trains on `label_end_date < (Y-1)-01-01` and calibrates on `Y-1` (`label_end_date < Y-01-01`).

| Year | Test Rows | Accuracy | Balanced Acc | Macro-F1 | Always-HOLD F1 | ECE Before | ECE After | Pred SELL Ret | Pred BUY Ret | BUY-SELL Spread (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2023 | 11760 | 0.5454 | 0.3368 | 0.2441 | 0.2347 | 0.0420 | 0.0668 | n/a | +2.179% | n/a [n/a, n/a] |
| 2024 | 11808 | 0.4756 | 0.3408 | 0.2372 | 0.2138 | 0.1131 | 0.0658 | n/a | +1.705% | n/a [n/a, n/a] |
| 2025 | 11952 | 0.5419 | 0.3348 | 0.2400 | 0.2344 | 0.1062 | 0.0670 | n/a | +0.867% | n/a [n/a, n/a] |
| 2026 | 10715 | 0.4599 | 0.3451 | 0.2669 | 0.2129 | 0.0407 | 0.0616 | +1.073% | +1.932% | +2.933% [+0.922%, +5.041%] |

## Year-by-Year Notes

- **2023**: BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2441) beats Always-HOLD (0.2347) by +0.0094, and isotonic calibration moved ECE from 0.0420 to 0.0668.
- **2024**: BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2372) beats Always-HOLD (0.2138) by +0.0234, and isotonic calibration moved ECE from 0.1131 to 0.0658.
- **2025**: BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2400) beats Always-HOLD (0.2344) by +0.0057, and isotonic calibration moved ECE from 0.1062 to 0.0670.
- **2026**: BUY-minus-SELL 5-day spread = +2.933% (95% CI [+0.922%, +5.041%]); 95% CI is strictly above 0: positive directional separation. Calibrated LightGBM macro-F1 (0.2669) beats Always-HOLD (0.2129) by +0.0540, and isotonic calibration moved ECE from 0.0407 to 0.0616.
