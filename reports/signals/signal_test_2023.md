# Step 2.3-S6: Out-of-Sample Signal Evaluation (2023)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `prior_correct + temperature scaling (T=1.6328) on 2022 (strictly purged)`
- **Train priors [SELL, HOLD, BUY]**: `[0.2571, 0.4301, 0.3128]`
- **Predicted class shares**: SELL `38.41%`, HOLD `13.43%`, BUY `48.16%`
- **Collapse check** (`min_share=3.0%`): **PASS**
- **Train split**: 46280 rows (`2017-12-08` .. `2021-12-24`, max `label_end_date` = `2021-12-31`)
- **Calibration split**: 11523 rows (`2022-01-03` .. `2022-12-23`, max `label_end_date` = `2022-12-30`)
- **Test split**: 11760 rows (`2023-01-02` .. `2023-12-29`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.2935 | 0.3561 | 0.2894 | 1.0215 | 0.271 (0.198/0.431) | 0.236 (0.597/0.147) | 0.361 (0.285/0.490) |
| LightGBM (uncalibrated) | 0.4503 | 0.3551 | 0.3527 | 1.0493 | 0.166 (0.277/0.118) | 0.594 (0.568/0.623) | 0.298 (0.276/0.324) |
| Trend rule | 0.3782 | 0.3339 | 0.3213 | 21.4751 | 0.140 (0.177/0.116) | 0.478 (0.560/0.416) | 0.346 (0.274/0.469) |
| Class-prior random | 0.3688 | 0.3356 | 0.3303 | 21.8011 | 0.214 (0.180/0.265) | 0.484 (0.548/0.434) | 0.293 (0.279/0.308) |
| Always-HOLD | 0.5433 | 0.3333 | 0.2347 | 15.7745 | 0.000 (0.000/0.000) | 0.704 (0.543/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 893 (43.1%) | 182 (8.8%) | 999 (48.2%) | 2074 | 43.1% |
| **HOLD** | 2398 (37.5%) | 942 (14.7%) | 3049 (47.7%) | 6389 | 14.7% |
| **BUY** | 1226 (37.2%) | 455 (13.8%) | 1616 (49.0%) | 3297 | 49.0% |

## Probability Calibration (Chosen-Class ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.0420`
- **ECE after calibration (prior_temp, chosen-class confidence)**: `0.0871`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 3807 | 0.324 | 0.2774 | 0.1752 | 0.1022 | 0.0331 |
| [0.3, 0.4] | 6193 | 0.527 | 0.3565 | 0.2881 | 0.0684 | 0.0360 |
| [0.4, 0.5] | 1760 | 0.150 | 0.4481 | 0.5682 | 0.1201 | 0.0180 |
| [0.5, 0.6] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.6, 0.7] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.3 | 5664 | 28.5% | +0.717% | 158 |
| BUY | >= 0.4 | 181 | 32.0% | +2.219% | 69 |
| BUY | >= 0.5 | 0 | n/a | n/a | 0 |
| BUY | >= 0.6 | 0 | n/a | n/a | 0 |
| BUY | >= 0.7 | 0 | n/a | n/a | 0 |
| SELL | >= 0.3 | 710 | 31.8% | +0.630% | 98 |
| SELL | >= 0.4 | 0 | n/a | n/a | 0 |
| SELL | >= 0.5 | 0 | n/a | n/a | 0 |
| SELL | >= 0.6 | 0 | n/a | n/a | 0 |
| SELL | >= 0.7 | 0 | n/a | n/a | 0 |

## Realised 5-Day Forward Return & BUY-minus-SELL Spread (Date-Averaged)

| Predicted Signal | Mean 5d Return | Predictions | Dates |
|---|---:|---:|---:|
| SELL | +0.392% | 4517 | 127 |
| HOLD | +0.647% | 1579 | 151 |
| BUY | +0.717% | 5664 | 158 |

- **BUY-minus-SELL spread, calibrated (dates=40)**: `-0.052%` (95% date-block bootstrap CI: `[-1.736%, +1.491%]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (dates=50)**: `-1.364%` (95% date-block bootstrap CI: `[-2.789%, +0.073%]`, 1,000 resamples)
- **Spearman rank-IC of `edge` vs `fwd_ret_5d` (dates=245)**: `-0.0104` (95% date-block bootstrap CI: `[-0.0292, +0.0091]`, 1,000 resamples)
- **Q5-minus-Q1 forward return spread ranked by `edge` (dates=245)**: `+0.001%` (95% date-block bootstrap CI: `[-0.250%, +0.245%]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL 5-day spread = -0.052% (95% CI [-1.736%, +1.491%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=-0.0104 [-0.0292, +0.0091], Q5-Q1=+0.001% [-0.250%, +0.245%], collapse=PASS. LightGBM (prior_temp) macro-F1 (0.2894) vs Always-HOLD (0.2347) = +0.0547; chosen-class ECE 0.0420 -> 0.0871.
