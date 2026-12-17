# Step 2.3-S6: Out-of-Sample Signal Evaluation (2026)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `prior_correct + temperature scaling (T=0.7284) on 2025 (strictly purged)`
- **Train priors [SELL, HOLD, BUY]**: `[0.2447, 0.4519, 0.3034]`
- **Predicted class shares**: SELL `1.75%`, HOLD `79.79%`, BUY `18.45%`
- **Collapse check** (`min_share=3.0%`): **FAIL**
- **Train split**: 81606 rows (`2017-12-08` .. `2024-12-23`, max `label_end_date` = `2024-12-31`)
- **Calibration split**: 11712 rows (`2025-01-01` .. `2025-12-23`, max `label_end_date` = `2025-12-31`)
- **Test split**: 10715 rows (`2026-01-01` .. `2026-12-02`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.4509 | 0.3577 | 0.3034 | 1.0760 | 0.035 (0.293/0.018) | 0.613 (0.487/0.828) | 0.262 (0.311/0.227) |
| LightGBM (uncalibrated) | 0.4140 | 0.3618 | 0.3497 | 1.0857 | 0.189 (0.288/0.141) | 0.559 (0.504/0.629) | 0.300 (0.286/0.316) |
| Trend rule | 0.3166 | 0.3001 | 0.2992 | 23.6050 | 0.273 (0.249/0.302) | 0.413 (0.458/0.376) | 0.212 (0.202/0.222) |
| Class-prior random | 0.3471 | 0.3226 | 0.3218 | 22.5509 | 0.250 (0.266/0.237) | 0.453 (0.461/0.446) | 0.262 (0.242/0.286) |
| Always-HOLD | 0.4692 | 0.3333 | 0.2129 | 18.3347 | 0.000 (0.000/0.000) | 0.639 (0.469/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 55 (1.8%) | 2352 (79.0%) | 571 (19.2%) | 2978 | 1.8% |
| **HOLD** | 75 (1.5%) | 4161 (82.8%) | 791 (15.7%) | 5027 | 82.8% |
| **BUY** | 58 (2.1%) | 2037 (75.2%) | 615 (22.7%) | 2710 | 22.7% |

## Probability Calibration (Chosen-Class ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.0417`
- **ECE after calibration (prior_temp, chosen-class confidence)**: `0.0538`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 188 | 0.018 | 0.2571 | 0.2926 | 0.0354 | 0.0006 |
| [0.3, 0.4] | 1795 | 0.168 | 0.3395 | 0.3097 | 0.0298 | 0.0050 |
| [0.4, 0.5] | 1984 | 0.185 | 0.4767 | 0.4294 | 0.0473 | 0.0088 |
| [0.5, 0.6] | 5624 | 0.525 | 0.5512 | 0.4801 | 0.0711 | 0.0373 |
| [0.6, 0.7] | 1124 | 0.105 | 0.6141 | 0.5943 | 0.0198 | 0.0021 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.3 | 1977 | 31.1% | +0.129% | 190 |
| BUY | >= 0.4 | 182 | 32.4% | +1.369% | 53 |
| BUY | >= 0.5 | 0 | n/a | n/a | 0 |
| BUY | >= 0.6 | 0 | n/a | n/a | 0 |
| BUY | >= 0.7 | 0 | n/a | n/a | 0 |
| SELL | >= 0.3 | 0 | n/a | n/a | 0 |
| SELL | >= 0.4 | 0 | n/a | n/a | 0 |
| SELL | >= 0.5 | 0 | n/a | n/a | 0 |
| SELL | >= 0.6 | 0 | n/a | n/a | 0 |
| SELL | >= 0.7 | 0 | n/a | n/a | 0 |

## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)

| Predicted Signal | Mean 5d Return | Predictions | Dates |
|---|---:|---:|---:|
| SELL | +0.593% | 188 | 57 |
| HOLD | -0.059% | 8550 | 223 |
| BUY | +0.129% | 1977 | 190 |

- **BUY-minus-SELL spread, calibrated (dates=36)**: `+0.216%` (95% date-block bootstrap CI: `[-0.951%, +1.483%]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (dates=106)**: `-0.060%` (95% date-block bootstrap CI: `[-0.590%, +0.411%]`, 1,000 resamples)
- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates=223)**: `+0.0158` (95% date-block bootstrap CI: `[-0.0081, +0.0394]`, 1,000 resamples)
- **Q5-minus-Q1 forward return spread ranked by `edge` (dates=223)**: `+0.239%` (95% date-block bootstrap CI: `[+0.011%, +0.463%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL 5-day spread = +0.216% (95% CI [-0.951%, +1.483%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=+0.0158 [-0.0081, +0.0394], Q5-Q1=+0.239% [+0.011%, +0.463%], collapse=FAIL. LightGBM (prior_temp) macro-F1 (0.3034) vs Always-HOLD (0.2129) = +0.0905; chosen-class ECE 0.0417 -> 0.0538.
