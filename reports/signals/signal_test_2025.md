# Step 2.3-S6: Out-of-Sample Signal Evaluation (2025)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `prior_correct + temperature scaling (T=1.3813) on 2024 (strictly purged)`
- **Train priors [SELL, HOLD, BUY]**: `[0.2448, 0.4486, 0.3066]`
- **Predicted class shares**: SELL `16.57%`, HOLD `48.41%`, BUY `35.02%`
- **Collapse check** (`min_share=3.0%`): **PASS**
- **Train split**: 69798 rows (`2017-12-08` .. `2023-12-21`, max `label_end_date` = `2023-12-29`)
- **Calibration split**: 11568 rows (`2024-01-01` .. `2024-12-23`, max `label_end_date` = `2024-12-31`)
- **Test split**: 11952 rows (`2025-01-01` .. `2025-12-31`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.4562 | 0.4108 | 0.4082 | 1.0068 | 0.297 (0.331/0.270) | 0.574 (0.609/0.544) | 0.353 (0.305/0.419) |
| LightGBM (uncalibrated) | 0.5049 | 0.3781 | 0.3669 | 1.0390 | 0.151 (0.313/0.099) | 0.656 (0.573/0.769) | 0.293 (0.327/0.266) |
| Trend rule | 0.3416 | 0.3184 | 0.3130 | 22.7398 | 0.231 (0.211/0.256) | 0.451 (0.537/0.388) | 0.257 (0.219/0.311) |
| Class-prior random | 0.3761 | 0.3377 | 0.3348 | 21.5492 | 0.222 (0.202/0.247) | 0.497 (0.548/0.455) | 0.285 (0.263/0.311) |
| Always-HOLD | 0.5421 | 0.3333 | 0.2344 | 15.8158 | 0.000 (0.000/0.000) | 0.703 (0.542/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 655 (27.0%) | 914 (37.7%) | 856 (35.3%) | 2425 | 27.0% |
| **HOLD** | 903 (13.9%) | 3522 (54.4%) | 2054 (31.7%) | 6479 | 54.4% |
| **BUY** | 422 (13.8%) | 1350 (44.3%) | 1276 (41.9%) | 3048 | 41.9% |

## Probability Calibration (Chosen-Class ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.1062`
- **ECE after calibration (prior_temp, chosen-class confidence)**: `0.0787`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 1980 | 0.166 | 0.2727 | 0.3308 | 0.0581 | 0.0096 |
| [0.3, 0.4] | 4158 | 0.348 | 0.3324 | 0.3035 | 0.0289 | 0.0101 |
| [0.4, 0.5] | 4442 | 0.372 | 0.4791 | 0.5831 | 0.1040 | 0.0386 |
| [0.5, 0.6] | 1372 | 0.115 | 0.5125 | 0.6895 | 0.1770 | 0.0203 |
| [0.6, 0.7] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.3 | 4186 | 30.5% | +0.222% | 238 |
| BUY | >= 0.4 | 28 | 50.0% | +3.487% | 28 |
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
| SELL | -0.096% | 1980 | 114 |
| HOLD | +0.366% | 5786 | 249 |
| BUY | +0.222% | 4186 | 238 |

- **BUY-minus-SELL spread, calibrated (dates=103)**: `+0.052%` (95% date-block bootstrap CI: `[-0.370%, +0.467%]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (dates=42)**: `-0.374%` (95% date-block bootstrap CI: `[-1.171%, +0.526%]`, 1,000 resamples)
- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates=249)**: `+0.0494` (95% date-block bootstrap CI: `[+0.0258, +0.0741]`, 1,000 resamples)
- **Q5-minus-Q1 forward return spread ranked by `edge` (dates=249)**: `+0.329%` (95% date-block bootstrap CI: `[+0.110%, +0.557%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL 5-day spread = +0.052% (95% CI [-0.370%, +0.467%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=+0.0494 [+0.0258, +0.0741], Q5-Q1=+0.329% [+0.110%, +0.557%], collapse=PASS. LightGBM (prior_temp) macro-F1 (0.4082) vs Always-HOLD (0.2344) = +0.1738; chosen-class ECE 0.1062 -> 0.0787.
