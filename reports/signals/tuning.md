# Step 2.3-S5: LightGBM Optuna Hyperparameter Tuning

- **Fold mode**: `purged_chronological`
- **Tune end**: `2021-12-31` (asserted all `label_end_date <= 2021-12-31`)
- **Rows used**: 46280 (`2017-12-08` .. `2021-12-24`, max `label_end_date` = `2021-12-31`)
- **Trials / Folds / Embargo**: 40 trials, 3 folds, embargo=5d, seed=42

## Top-5 Trials

| Rank | Trial | Mean Macro-F1 | Fold Std | num_leaves | max_depth | lr | n_estimators | min_child_samples | subsample | colsample | reg_lambda | reg_alpha |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 38 | 0.3719 | 0.0255 | 31 | 3 | 0.0140 | 143 | 266 | 0.733 | 0.909 | 19.881 | 2.989 |
| 2 | 35 | 0.3713 | 0.0297 | 27 | 3 | 0.0114 | 163 | 393 | 0.703 | 0.956 | 4.811 | 2.430 |
| 3 | 15 | 0.3711 | 0.0307 | 28 | 3 | 0.0199 | 126 | 437 | 0.663 | 0.934 | 11.277 | 1.951 |
| 4 | 25 | 0.3703 | 0.0264 | 33 | 3 | 0.0149 | 128 | 359 | 0.666 | 0.961 | 5.812 | 3.683 |
| 5 | 34 | 0.3701 | 0.0243 | 37 | 3 | 0.0153 | 126 | 378 | 0.735 | 0.996 | 16.244 | 2.612 |

## Fold-Wise Scores: Best Tuned vs S4 Default Params (Same Folds)

| Fold | Train Range (n) | Val Range (n) | S4 Default Macro-F1 | Best Tuned Macro-F1 | Diff (Best - Default) |
|---|---|---|---:|---:|---:|
| Fold 1 | `2017-12-08..2018-12-06` (11030) | `2018-12-14..2019-12-26` (11703) | 0.3492 | 0.3502 | +0.0010 |
| Fold 2 | `2017-12-08..2019-12-18` (22733) | `2019-12-27..2020-12-23` (11656) | 0.3798 | 0.4000 | +0.0201 |
| Fold 3 | `2017-12-08..2020-12-16` (34389) | `2020-12-24..2021-12-24` (11656) | 0.3568 | 0.3654 | +0.0086 |
| **Mean** | — | — | **0.3620** | **0.3719** | **+0.0099** |
| **Fold Std** | — | — | 0.0159 | 0.0255 | — |

## Fold Noise Assessment

The mean macro-F1 gain over S4 defaults (+0.0099) does not exceed the fold-to-fold standard deviation (0.0255), indicating the apparent improvement is within fold-to-fold noise.
