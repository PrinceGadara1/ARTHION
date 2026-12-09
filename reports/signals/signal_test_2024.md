# Step 2.3-S6: Out-of-Sample Signal Evaluation (2024)

- **Frozen params**: `reports/signals/best_params.json` (tune_end=`2021-12-31`, seed=42)
- **Class weight**: `balanced`
- **Calibration mode**: `one-vs-rest isotonic on 2023 (strictly purged)`
- **Train split**: 58038 rows (`2017-12-08` .. `2022-12-23`, max `label_end_date` = `2022-12-30`)
- **Calibration split**: 11520 rows (`2023-01-02` .. `2023-12-21`, max `label_end_date` = `2023-12-29`)
- **Test split**: 11808 rows (`2024-01-01` .. `2024-12-31`)

## Summary Metrics & S4 Baselines

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (calibrated) | 0.4756 | 0.3408 | 0.2372 | 1.0910 | 0.000 (0.000/0.000) | 0.641 (0.475/0.984) | 0.071 (0.518/0.038) |
| LightGBM (uncalibrated) | 0.3260 | 0.3409 | 0.2339 | 1.1024 | 0.000 (0.000/0.000) | 0.273 (0.504/0.187) | 0.428 (0.288/0.835) |
| Trend rule | 0.3576 | 0.3452 | 0.3159 | 22.1893 | 0.142 (0.240/0.101) | 0.415 (0.493/0.358) | 0.391 (0.296/0.577) |
| Class-prior random | 0.3547 | 0.3342 | 0.3336 | 22.2887 | 0.257 (0.248/0.267) | 0.449 (0.472/0.429) | 0.294 (0.283/0.307) |
| Always-HOLD | 0.4721 | 0.3333 | 0.2138 | 18.2317 | 0.000 (0.000/0.000) | 0.641 (0.472/1.000) | 0.000 (0.000/0.000) |

## Confusion Matrix — LightGBM (Calibrated)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Support | Row Recall |
|---|---:|---:|---:|---:|---:|
| **SELL** | 0 (0.0%) | 2844 (98.9%) | 32 (1.1%) | 2876 | 0.0% |
| **HOLD** | 0 (0.0%) | 5488 (98.4%) | 87 (1.6%) | 5575 | 98.4% |
| **BUY** | 0 (0.0%) | 3229 (96.2%) | 128 (3.8%) | 3357 | 3.8% |

## Probability Calibration (ECE, 10 Bins)

- **ECE before calibration (raw LightGBM)**: `0.1131`
- **ECE after calibration (one-vs-rest isotonic)**: `0.0658`

| Bin | Count | Fraction | Mean Confidence | Empirical Accuracy | |Gap| | ECE Contrib |
|---|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.1, 0.2] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.2, 0.3] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.3, 0.4] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.4, 0.5] | 496 | 0.042 | 0.4816 | 0.4516 | 0.0300 | 0.0013 |
| [0.5, 0.6] | 11258 | 0.953 | 0.5437 | 0.4762 | 0.0675 | 0.0643 |
| [0.6, 0.7] | 54 | 0.005 | 0.6291 | 0.5741 | 0.0550 | 0.0003 |
| [0.7, 0.8] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.8, 0.9] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |
| [0.9, 1.0] | 0 | 0.000 | n/a | n/a | n/a | 0.0000 |

## Confidence Buckets (Calibrated Probabilities)

| Predicted Signal | Threshold | Count | Hit Rate | Mean 5d Return (Date-Avg) | Dates |
|---|---:|---:|---:|---:|---:|
| BUY | >= 0.4 | 247 | 51.8% | +1.705% | 29 |
| BUY | >= 0.5 | 1 | 100.0% | +9.506% | 1 |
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
| HOLD | +0.228% | 11561 | 246 |
| BUY | +1.705% | 247 | 29 |

- **BUY-minus-SELL spread, calibrated (paired dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)
- **BUY-minus-SELL spread, uncalibrated (paired dates=0)**: `n/a` (95% date-block bootstrap CI: `[n/a, n/a]`, 1,000 resamples)

## Interpretation

BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Calibrated LightGBM macro-F1 (0.2372) beats Always-HOLD (0.2138) by +0.0234, and isotonic calibration moved ECE from 0.1131 to 0.0658.
