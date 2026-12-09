# Step 2.3-S6: Out-of-Sample Signal Evaluation (2025)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `one-vs-rest isotonic on 2024 (strictly purged)`
- **Train split**: 69798 rows (`2017-12-08` .. `2023-12-21`, max `label_end_date` = `2023-12-29`)
- **Calibration split**: 11568 rows (`2024-01-01` .. `2024-12-23`, max `label_end_date` = `2024-12-31`)
- **Test split**: 11952 rows (`2025-01-01` .. `2025-12-31`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.5419 | 0.3348 | 0.2400 | 1.0074 | 0.000 (0.000/0.000) | 0.703 (0.543/0.996) | 0.017 (0.365/0.009) |
| LightGBM (uncalibrated) | 0.5049 | 0.3781 | 0.3669 | 1.0390 | 0.151 (0.313/0.099) | 0.656 (0.573/0.769) | 0.293 (0.327/0.266) |
| Trend rule | 0.3416 | 0.3184 | 0.3130 | 22.7398 | 0.231 (0.211/0.256) | 0.451 (0.537/0.388) | 0.257 (0.219/0.311) |
| Class-prior random | 0.3761 | 0.3377 | 0.3348 | 21.5492 | 0.222 (0.202/0.247) | 0.497 (0.548/0.455) | 0.285 (0.263/0.311) |
| Always-HOLD | 0.5421 | 0.3333 | 0.2344 | 15.8158 | 0.000 (0.000/0.000) | 0.703 (0.542/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 0 (0.0%) | 2407 (99.3%) | 18 (0.7%) | 2425 | 0.0% |
| **HOLD** | 0 (0.0%) | 6450 (99.6%) | 29 (0.4%) | 6479 | 99.6% |
| **BUY** | 0 (0.0%) | 3021 (99.1%) | 27 (0.9%) | 3048 | 0.9% |

## Probability Calibration (ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.1062`
- **ECE after calibration (one-vs-rest isotonic)**: `0.0670`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.3, 0.4] | 269 | 0.023 | 0.3901 | 0.3755 | 0.0146 | 0.0003 |
| [0.4, 0.5] | 11163 | 0.934 | 0.4747 | 0.5377 | 0.0630 | 0.0589 |
| [0.5, 0.6] | 519 | 0.043 | 0.5385 | 0.7187 | 0.1802 | 0.0078 |
| [0.6, 0.7] | 1 | 0.000 | 0.6121 | 1.0000 | 0.3879 | 0.0000 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.4 | 9 | 44.4% | +1.570% | 9 |
| BUY | >= 0.5 | 2 | 50.0% | +0.495% | 2 |
| BUY | >= 0.6 | 1 | 100.0% | +2.164% | 1 |
| BUY | >= 0.7 | 0 | n/a | n/a | 0 |
| SELL | >= 0.4 | 0 | n/a | n/a | 0 |
| SELL | >= 0.5 | 0 | n/a | n/a | 0 |
| SELL | >= 0.6 | 0 | n/a | n/a | 0 |
| SELL | >= 0.7 | 0 | n/a | n/a | 0 |

## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)

| Predicted Signal | Mean 5d Return | Predictions | Dates |
|---|---:|---:|---:|
| SELL | n/a | 0 | 0 |
| HOLD | +0.287% | 11878 | 249 |
| BUY | +0.867% | 74 | 64 |

- **BUY-minus-SELL spread, calibrated (paired dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (paired dates=42)**: `-0.374%` (95% date-block bootstrap CI: `[-1.171%, +0.526%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2400) beats Always-HOLD (0.2344) by +0.0057, and isotonic calibration moved ECE from 0.1062 to 0.0670.
