# Step 2.3-S6: Out-of-Sample Signal Evaluation (2023)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `one-vs-rest isotonic on 2022 (strictly purged)`
- **Train split**: 46280 rows (`2017-12-08` .. `2021-12-24`, max `label_end_date` = `2021-12-31`)
- **Calibration split**: 11523 rows (`2022-01-03` .. `2022-12-23`, max `label_end_date` = `2022-12-30`)
- **Test split**: 11520 rows (`2023-01-02` .. `2023-12-21`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.5465 | 0.3369 | 0.2447 | 2.0449 | 0.000 (0.000/0.000) | 0.707 (0.548/0.997) | 0.027 (0.433/0.014) |
| LightGBM (uncalibrated) | 0.4510 | 0.3554 | 0.3533 | 1.0500 | 0.168 (0.277/0.121) | 0.596 (0.570/0.625) | 0.296 (0.275/0.321) |
| Trend rule | 0.3778 | 0.3324 | 0.3208 | 21.4908 | 0.142 (0.177/0.119) | 0.480 (0.560/0.421) | 0.340 (0.270/0.458) |
| Class-prior random | 0.3637 | 0.3330 | 0.3270 | 21.9765 | 0.220 (0.184/0.273) | 0.475 (0.539/0.425) | 0.286 (0.272/0.301) |
| Always-HOLD | 0.5444 | 0.3333 | 0.2350 | 15.7373 | 0.000 (0.000/0.000) | 0.705 (0.544/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 0 (0.0%) | 1994 (98.1%) | 39 (1.9%) | 2033 | 0.0% |
| **HOLD** | 0 (0.0%) | 6251 (99.7%) | 20 (0.3%) | 6271 | 99.7% |
| **BUY** | 0 (0.0%) | 3171 (98.6%) | 45 (1.4%) | 3216 | 1.4% |

## Probability Calibration (ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.0432`
- **ECE after calibration (one-vs-rest isotonic)**: `0.0672`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.3, 0.4] | 954 | 0.083 | 0.3892 | 0.4853 | 0.0961 | 0.0080 |
| [0.4, 0.5] | 6522 | 0.566 | 0.4633 | 0.5399 | 0.0766 | 0.0434 |
| [0.5, 0.6] | 2746 | 0.238 | 0.5343 | 0.5736 | 0.0393 | 0.0094 |
| [0.6, 0.7] | 1296 | 0.113 | 0.6258 | 0.5679 | 0.0579 | 0.0065 |
| [0.7, 0.8] | 2 | 0.000 | 0.7395 | 0.5000 | 0.2395 | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.4 | 1 | 0.0% | -2.701% | 1 |
| BUY | >= 0.5 | 1 | 0.0% | -2.701% | 1 |
| BUY | >= 0.6 | 0 | n/a | n/a | 0 |
| BUY | >= 0.7 | 0 | n/a | n/a | 0 |
| SELL | >= 0.4 | 0 | n/a | n/a | 0 |
| SELL | >= 0.5 | 0 | n/a | n/a | 0 |
| SELL | >= 0.6 | 0 | n/a | n/a | 0 |
| SELL | >= 0.7 | 0 | n/a | n/a | 0 |

## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)

| Predicted Signal | Mean 5d Return | Predictions | Dates |
|---|---:|---:|---:|
| SELL | n/a | 0 | 0 |
| HOLD | +0.493% | 11416 | 240 |
| BUY | +2.179% | 104 | 61 |

- **BUY-minus-SELL spread, calibrated (paired dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (paired dates=50)**: `-1.364%` (95% date-block bootstrap CI: `[-2.789%, +0.073%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2447) beats Always-HOLD (0.2350) by +0.0097, and isotonic calibration moved ECE from 0.0432 to 0.0672.
