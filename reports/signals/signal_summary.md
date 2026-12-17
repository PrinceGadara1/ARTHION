# Step 2.3-S6: Multi-Year Out-of-Sample Signal Evaluation Summary

Frozen hyperparameters from `reports/signals/best_params.json`; calibration method `prior_temp`; each year `Y` trains on `label_end_date < (Y-1)-01-01` and calibrates on `Y-1` (`label_end_date < Y-01-01`).

| Year | Rows | SELL% | BUY% | Collapse | Macro-F1 | Always-HOLD F1 | ECE Before | ECE After | Rank-IC (Dates) | Q5-Q1 Spread (Dates) | BUY-SELL Spread (Dates) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|
| 2023 | 11760 | 38.4% | 48.2% | PASS | 0.2894 | 0.2347 | 0.0420 | 0.0871 | -0.0104 [-0.0292, +0.0091] (245d) | +0.001% [-0.250%, +0.245%] (245d) | -0.052% [-1.736%, +1.491%] (40d) |
| 2024 | 11808 | 0.0% | 76.5% | FAIL | 0.2528 | 0.2138 | 0.1131 | 0.0996 | +0.0104 [-0.0173, +0.0368] (246d) | +0.184% [-0.049%, +0.420%] (246d) | n/a [n/a, n/a] (0d) |
| 2025 | 11952 | 16.6% | 35.0% | PASS | 0.4082 | 0.2344 | 0.1062 | 0.0787 | +0.0494 [+0.0258, +0.0741] (249d) | +0.329% [+0.110%, +0.557%] (249d) | +0.052% [-0.370%, +0.467%] (103d) |
| 2026 | 10715 | 1.8% | 18.5% | FAIL | 0.3034 | 0.2129 | 0.0417 | 0.0538 | +0.0158 [-0.0081, +0.0394] (223d) | +0.239% [+0.011%, +0.463%] (223d) | +0.216% [-0.951%, +1.483%] (36d) |

## Year-by-Year Notes

- **2023**: BUY-minus-SELL 5-day spread = -0.052% (95% CI [-1.736%, +1.491%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=-0.0104 [-0.0292, +0.0091], Q5-Q1=+0.001% [-0.250%, +0.245%], collapse=PASS. LightGBM (prior_temp) macro-F1 (0.2894) vs Always-HOLD (0.2347) = +0.0547; chosen-class ECE 0.0420 -> 0.0871.
- **2024**: BUY-minus-SELL spread could not be computed (insufficient paired BUY/SELL prediction dates). Rank-IC=+0.0104 [-0.0173, +0.0368], Q5-Q1=+0.184% [-0.049%, +0.420%], collapse=FAIL. LightGBM (prior_temp) macro-F1 (0.2528) vs Always-HOLD (0.2138) = +0.0390; chosen-class ECE 0.1131 -> 0.0996.
- **2025**: BUY-minus-SELL 5-day spread = +0.052% (95% CI [-0.370%, +0.467%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=+0.0494 [+0.0258, +0.0741], Q5-Q1=+0.329% [+0.110%, +0.557%], collapse=PASS. LightGBM (prior_temp) macro-F1 (0.4082) vs Always-HOLD (0.2344) = +0.1738; chosen-class ECE 0.1062 -> 0.0787.
- **2026**: BUY-minus-SELL 5-day spread = +0.216% (95% CI [-0.951%, +1.483%]); 95% CI includes 0: not distinguishable from chance. Rank-IC=+0.0158 [-0.0081, +0.0394], Q5-Q1=+0.239% [+0.011%, +0.463%], collapse=FAIL. LightGBM (prior_temp) macro-F1 (0.3034) vs Always-HOLD (0.2129) = +0.0905; chosen-class ECE 0.0417 -> 0.0538.
