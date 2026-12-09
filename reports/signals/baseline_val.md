# Step 2.3-S4: Baseline LightGBM Validation (2022)

- **Split mode**: `chronological embargoed`
- **Train rows**: 46280 (`2017-12-08` .. `2021-12-24`, max `label_end_date` = `2021-12-31`)
- **Validation rows**: 11523 (`2022-01-03` .. `2022-12-23`)
- **Guardrail**: Asserted zero `2023+` dates entered features, labels, or splits.

## Summary Metrics

| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | SELL F1 (P / R) | HOLD F1 (P / R) | BUY F1 (P / R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (balanced) | 0.3535 | 0.3569 | 0.3516 | 1.1660 | 0.318 (0.260/0.409) | 0.413 (0.518/0.344) | 0.324 (0.330/0.318) |
| LightGBM (unweighted) | 0.4019 | 0.3590 | 0.3466 | 1.1373 | 0.217 (0.257/0.188) | 0.548 (0.468/0.661) | 0.275 (0.346/0.228) |
| Trend rule | 0.3147 | 0.2983 | 0.2984 | 23.6703 | 0.219 (0.229/0.210) | 0.413 (0.420/0.407) | 0.263 (0.249/0.278) |
| Class-prior random | 0.3514 | 0.3367 | 0.3366 | 22.4024 | 0.263 (0.267/0.260) | 0.433 (0.431/0.435) | 0.314 (0.312/0.316) |
| Always-HOLD | 0.4263 | 0.3333 | 0.1992 | 19.8157 | 0.000 (0.000/0.000) | 0.598 (0.426/1.000) | 0.000 (0.000/0.000) |

## Mean 5-Day Forward Return by Predicted Class (Date-Averaged)

| Model / Baseline | Pred SELL (n) | Pred HOLD (n) | Pred BUY (n) |
|---|---:|---:|---:|
| LightGBM (balanced) | +0.283% (4874) | -0.256% (3267) | +0.577% (3382) |
| LightGBM (unweighted) | +0.393% (2263) | -0.170% (6948) | +0.454% (2312) |
| Trend rule | +0.507% (2847) | +0.111% (4760) | +0.011% (3916) |
| Class-prior random | +0.127% (3010) | +0.157% (4954) | +0.112% (3559) |
| Always-HOLD | n/a (0) | +0.127% (11523) | n/a (0) |

### Confusion Matrix — LightGBM (balanced)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Row Recall |
|---|---:|---:|---:|---:|
| **SELL** | 1266 (40.9%) | 845 (27.3%) | 986 (31.8%) | 40.9% |
| **HOLD** | 1941 (39.5%) | 1691 (34.4%) | 1280 (26.1%) | 34.4% |
| **BUY** | 1667 (47.4%) | 731 (20.8%) | 1116 (31.8%) | 31.8% |

### Confusion Matrix — LightGBM (unweighted)

| True \ Pred | SELL (0) | HOLD (1) | BUY (2) | Row Recall |
|---|---:|---:|---:|---:|
| **SELL** | 581 (18.8%) | 1838 (59.3%) | 678 (21.9%) | 18.8% |
| **HOLD** | 830 (16.9%) | 3249 (66.1%) | 833 (17.0%) | 66.1% |
| **BUY** | 852 (24.2%) | 1861 (53.0%) | 801 (22.8%) | 22.8% |
