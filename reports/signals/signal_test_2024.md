# Step 2.3-S6: Out-of-Sample Signal Evaluation (2024)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `prior_correct + temperature scaling (T=0.8795) on 2023 (strictly purged)`
- **Train priors [SELL, HOLD, BUY]**: `[0.2586, 0.4287, 0.3127]`
- **Predicted class shares**: SELL `0.00%`, HOLD `23.53%`, BUY `76.47%`
- **Collapse check** (`min_share=3.0%`): **FAIL**
- **Train split**: 58038 rows (`2017-12-08` .. `2022-12-23`, max `label_end_date` = `2022-12-30`)
- **Calibration split**: 11520 rows (`2023-01-02` .. `2023-12-21`, max `label_end_date` = `2023-12-29`)
- **Test split**: 11808 rows (`2024-01-01` .. `2024-12-31`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.3407 | 0.3444 | 0.2528 | 1.1094 | 0.000 (0.000/0.000) | 0.334 (0.502/0.250) | 0.424 (0.291/0.783) |
| LightGBM (uncalibrated) | 0.3260 | 0.3409 | 0.2339 | 1.1024 | 0.000 (0.000/0.000) | 0.273 (0.504/0.187) | 0.428 (0.288/0.835) |
| Trend rule | 0.3576 | 0.3452 | 0.3159 | 22.1893 | 0.142 (0.240/0.101) | 0.415 (0.493/0.358) | 0.391 (0.296/0.577) |
| Class-prior random | 0.3547 | 0.3342 | 0.3336 | 22.2887 | 0.257 (0.248/0.267) | 0.449 (0.472/0.429) | 0.294 (0.283/0.307) |
| Always-HOLD | 0.4721 | 0.3333 | 0.2138 | 18.2317 | 0.000 (0.000/0.000) | 0.641 (0.472/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 0 (0.0%) | 654 (22.7%) | 2222 (77.3%) | 2876 | 0.0% |
| **HOLD** | 0 (0.0%) | 1395 (25.0%) | 4180 (75.0%) | 5575 | 25.0% |
| **BUY** | 0 (0.0%) | 729 (21.7%) | 2628 (78.3%) | 3357 | 78.3% |

## Probability Calibration (Chosen-Class ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.1131`
- **ECE after calibration (prior_temp, chosen-class confidence)**: `0.0996`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.3, 0.4] | 3658 | 0.310 | 0.3820 | 0.2463 | 0.1357 | 0.0421 |
| [0.4, 0.5] | 5318 | 0.450 | 0.4339 | 0.3187 | 0.1151 | 0.0518 |
| [0.5, 0.6] | 2831 | 0.240 | 0.5275 | 0.5037 | 0.0238 | 0.0057 |
| [0.6, 0.7] | 1 | 0.000 | 0.6095 | 1.0000 | 0.3905 | 0.0000 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.3 | 9030 | 29.1% | +0.231% | 246 |
| BUY | >= 0.4 | 5372 | 32.1% | +0.130% | 216 |
| BUY | >= 0.5 | 285 | 49.8% | +1.898% | 30 |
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
| SELL | n/a | 0 | 0 |
| HOLD | +0.188% | 2778 | 184 |
| BUY | +0.231% | 9030 | 246 |

- **BUY-minus-SELL spread, calibrated (dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)
- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates=246)**: `+0.0104` (95% date-block bootstrap CI: `[-0.0173, +0.0368]`, 1,000 resamples)
- **Q5-minus-Q1 forward return spread ranked by `edge` (dates=246)**: `+0.184%` (95% date-block bootstrap CI: `[-0.049%, +0.420%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Rank-IC=+0.0104 [-0.0173, +0.0368], Q5-Q1=+0.184% [-0.049%, +0.420%], collapse=FAIL. LightGBM (prior_temp) macro-F1 (0.2528) vs Always-HOLD (0.2138) = +0.0390; chosen-class ECE 0.1131 -> 0.0996.
