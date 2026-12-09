# Step 2.3-S8: Per-Stock SHAP Explanations (2023-12-21)

- **Model**: Raw (uncalibrated) S6 LightGBM trained on `label_end_date < 2022-01-01` (46280 rows)
- **Target date**: `2023-12-21` (last `2023` trading day with 5-day label in sample)
- **Global SHAP plot** (2000 sampled `2023` rows): `shap_global.png`
- **Waterfall plot** (`RELIANCE`): `shap_waterfall_RELIANCE.png`

## RELIANCE — HOLD

- **Raw probabilities**: SELL=0.174, HOLD=0.415, BUY=0.411
- **Explanation**: The model recommends HOLD because 20-day volatility is 0.85%/day (28%), 60-day volatility is 0.91%/day (23%) and calendar seasonality (December) (18%).

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_20d` | 0.008509 | 20-day volatility is 0.85%/day | +0.1318 | 28.1% | positive |
| `vol_60d` | 0.009064 | 60-day volatility is 0.91%/day | +0.1062 | 22.6% | positive |
| `month` | 12 | calendar seasonality (December) | +0.0851 | 18.1% | positive |

## TCS — BUY

- **Raw probabilities**: SELL=0.178, HOLD=0.397, BUY=0.425
- **Explanation**: The model recommends BUY because dii_net_5d is unavailable (68%), NIFTY 50 5-day trend is up (11%) and fii_net_5d is unavailable (6%).

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `dii_net_5d` | NaN | dii_net_5d is unavailable | +0.2791 | 67.8% | positive |
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0441 | 10.7% | positive |
| `fii_net_5d` | NaN | fii_net_5d is unavailable | +0.0258 | 6.3% | positive |

## INFY — BUY

- **Raw probabilities**: SELL=0.186, HOLD=0.372, BUY=0.442
- **Explanation**: The model recommends BUY because dii_net_5d is unavailable (68%), NIFTY 50 5-day trend is up (11%) and fii_net_5d is unavailable (6%).

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `dii_net_5d` | NaN | dii_net_5d is unavailable | +0.2791 | 67.9% | positive |
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0447 | 10.9% | positive |
| `fii_net_5d` | NaN | fii_net_5d is unavailable | +0.0258 | 6.3% | positive |

## HDFCBANK — HOLD

- **Raw probabilities**: SELL=0.173, HOLD=0.426, BUY=0.401
- **Explanation**: The model recommends HOLD because 20-day volatility is 1.02%/day (29%), 60-day volatility is 0.89%/day (26%) and calendar seasonality (December) (18%).

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_20d` | 0.01016 | 20-day volatility is 1.02%/day | +0.1311 | 29.0% | positive |
| `vol_60d` | 0.008928 | 60-day volatility is 0.89%/day | +0.1195 | 26.4% | positive |
| `month` | 12 | calendar seasonality (December) | +0.0835 | 18.5% | positive |

## ITC — HOLD

- **Raw probabilities**: SELL=0.165, HOLD=0.432, BUY=0.402
- **Explanation**: The model recommends HOLD because 20-day volatility is 1.25%/day (28%), 60-day volatility is 1.00%/day (27%) and calendar seasonality (December) (18%).

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_20d` | 0.01254 | 20-day volatility is 1.25%/day | +0.1263 | 27.9% | positive |
| `vol_60d` | 0.01003 | 60-day volatility is 1.00%/day | +0.1237 | 27.3% | positive |
| `month` | 12 | calendar seasonality (December) | +0.0811 | 17.9% | positive |
