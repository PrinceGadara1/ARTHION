# Step 2.3-S6: Out-of-Sample Signal Evaluation (2026)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `one-vs-rest isotonic on 2025 (strictly purged)`
- **Train split**: 81606 rows (`2017-12-08` .. `2024-12-23`, max `label_end_date` = `2024-12-31`)
- **Calibration split**: 11712 rows (`2025-01-01` .. `2025-12-23`, max `label_end_date` = `2025-12-31`)
- **Test split**: 10715 rows (`2026-01-01` .. `2026-12-02`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.4599 | 0.3451 | 0.2669 | 1.1540 | 0.002 (0.167/0.001) | 0.627 (0.477/0.916) | 0.171 (0.307/0.119) |
| LightGBM (uncalibrated) | 0.4135 | 0.3620 | 0.3502 | 1.0863 | 0.191 (0.290/0.142) | 0.559 (0.505/0.625) | 0.301 (0.286/0.319) |
| Trend rule | 0.3163 | 0.3002 | 0.2993 | 23.6147 | 0.274 (0.250/0.302) | 0.412 (0.457/0.375) | 0.213 (0.203/0.224) |
| Class-prior random | 0.3468 | 0.3223 | 0.3215 | 22.5606 | 0.250 (0.265/0.236) | 0.453 (0.461/0.445) | 0.262 (0.242/0.285) |
| Always-HOLD | 0.4692 | 0.3333 | 0.2129 | 18.3347 | 0.000 (0.000/0.000) | 0.639 (0.469/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 3 (0.1%) | 2662 (89.4%) | 311 (10.5%) | 2976 | 0.1% |
| **HOLD** | 9 (0.2%) | 4603 (91.6%) | 415 (8.3%) | 5027 | 91.6% |
| **BUY** | 6 (0.2%) | 2384 (87.9%) | 322 (11.9%) | 2712 | 11.9% |

## Probability Calibration (ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.0407`
- **ECE after calibration (one-vs-rest isotonic)**: `0.0616`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.3, 0.4] | 396 | 0.037 | 0.3887 | 0.3914 | 0.0027 | 0.0001 |
| [0.4, 0.5] | 3821 | 0.357 | 0.4545 | 0.4030 | 0.0514 | 0.0183 |
| [0.5, 0.6] | 4810 | 0.449 | 0.5448 | 0.4694 | 0.0753 | 0.0338 |
| [0.6, 0.7] | 1641 | 0.153 | 0.6335 | 0.5746 | 0.0588 | 0.0090 |
| [0.7, 0.8] | 45 | 0.004 | 0.7317 | 0.6667 | 0.0651 | 0.0003 |
| [0.8, 0.9] | 2 | 0.000 | 0.8297 | 1.0000 | 0.1703 | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.4 | 928 | 29.1% | +1.854% | 148 |
| BUY | >= 0.5 | 350 | 32.9% | +0.441% | 82 |
| BUY | >= 0.6 | 20 | 50.0% | +2.494% | 14 |
| BUY | >= 0.7 | 8 | 75.0% | +3.207% | 8 |
| SELL | >= 0.4 | 0 | n/a | n/a | 0 |
| SELL | >= 0.5 | 0 | n/a | n/a | 0 |
| SELL | >= 0.6 | 0 | n/a | n/a | 0 |
| SELL | >= 0.7 | 0 | n/a | n/a | 0 |

## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)

| Predicted Signal | Mean 5d Return | Predictions | Dates |
|---|---:|---:|---:|
| SELL | +1.073% | 18 | 12 |
| HOLD | -0.039% | 9649 | 224 |
| BUY | +1.932% | 1048 | 167 |

- **BUY-minus-SELL spread, calibrated (paired dates=5)**: `+2.933%` (95% date-block bootstrap CI: `[+0.922%, +5.041%]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (paired dates=109)**: `-0.202%` (95% date-block bootstrap CI: `[-0.842%, +0.383%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL 5-day spread = +2.933% (95% CI [+0.922%, +5.041%]); 95% CI is strictly above 0: positive directional separation. Calibrated LightGBM macro-F1 (0.2669) beats Always-HOLD (0.2129) by +0.0540, and isotonic calibration moved ECE from 0.0407 to 0.0616.
