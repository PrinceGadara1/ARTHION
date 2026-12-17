# Step 2.3-S8 / F4: Per-Stock SHAP Explanations (`2023-12-21` & Latest Date)

- **Global SHAP plot** (2000 sampled `2023` rows): `shap_global.png`
- **Waterfall plot** (`RELIANCE` on `2023-12-21`): `shap_waterfall_RELIANCE.png`

## 1. Historical OOS Sample (`2023-12-21`)

- **Model**: F3 `prior_temp` LightGBM trained on `label_end_date < 2022-01-01` (46280 rows), temperature T=1.6328 on `2022`

### RELIANCE — BUY

- **Probabilities**: SELL=0.191, HOLD=0.445, BUY=0.364 (confidence=0.364)
- **Explanation**: The model recommends BUY because NIFTY 50 5-day trend is up (11%), NIFTY 50 20-day trend is up (5%) and 60-day volatility is 0.91%/day (4%). (75% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0445 | 11.0% | positive |
| `nifty_ret_20d` | 0.07285 | NIFTY 50 20-day trend is up | +0.0195 | 4.8% | positive |
| `vol_60d` | 0.009064 | 60-day volatility is 0.91%/day | -0.0152 | 3.7% | negative |

### TCS — BUY

- **Probabilities**: SELL=0.194, HOLD=0.434, BUY=0.372 (confidence=0.372)
- **Explanation**: The model recommends BUY because NIFTY 50 5-day trend is up (11%), NIFTY 50 20-day trend is up (5%) and 60-day volatility is 1.25%/day (4%). (76% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0441 | 10.7% | positive |
| `nifty_ret_20d` | 0.07285 | NIFTY 50 20-day trend is up | +0.0195 | 4.7% | positive |
| `vol_60d` | 0.01245 | 60-day volatility is 1.25%/day | -0.0147 | 3.6% | negative |

### INFY — BUY

- **Probabilities**: SELL=0.200, HOLD=0.418, BUY=0.382 (confidence=0.382)
- **Explanation**: The model recommends BUY because NIFTY 50 5-day trend is up (11%), NIFTY 50 20-day trend is up (5%) and 60-day volatility is 1.38%/day (4%). (76% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0447 | 10.9% | positive |
| `nifty_ret_20d` | 0.07285 | NIFTY 50 20-day trend is up | +0.0195 | 4.7% | positive |
| `vol_60d` | 0.01385 | 60-day volatility is 1.38%/day | -0.0152 | 3.7% | negative |

### HDFCBANK — BUY

- **Probabilities**: SELL=0.190, HOLD=0.452, BUY=0.358 (confidence=0.358)
- **Explanation**: The model recommends BUY because NIFTY 50 5-day trend is up (11%), NIFTY 50 20-day trend is up (5%) and 60-day volatility is 0.89%/day (4%). (74% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0435 | 10.7% | positive |
| `nifty_ret_20d` | 0.07285 | NIFTY 50 20-day trend is up | +0.0195 | 4.8% | positive |
| `vol_60d` | 0.008928 | 60-day volatility is 0.89%/day | -0.0152 | 3.7% | negative |

### ITC — BUY

- **Probabilities**: SELL=0.185, HOLD=0.456, BUY=0.359 (confidence=0.359)
- **Explanation**: The model recommends BUY because NIFTY 50 5-day trend is up (11%), NIFTY 50 20-day trend is up (5%) and 60-day volatility is 1.00%/day (4%). (75% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `nifty_ret_5d` | 0.003416 | NIFTY 50 5-day trend is up | +0.0447 | 11.0% | positive |
| `nifty_ret_20d` | 0.07285 | NIFTY 50 20-day trend is up | +0.0195 | 4.8% | positive |
| `vol_60d` | 0.01003 | 60-day volatility is 1.00%/day | -0.0156 | 3.8% | negative |

## 2. Latest Date Sample (`2026-12-07`)

- **Model**: F3 `prior_temp` LightGBM trained on `label_end_date < 2025-11-21` (92214 rows), temperature T=1.0186 on trailing 250 trading days

### RELIANCE — HOLD

- **Probabilities**: SELL=0.238, HOLD=0.463, BUY=0.299 (confidence=0.463)
- **Explanation**: The model recommends HOLD because 60-day volatility is 1.98%/day (49%), 20-day volatility is 1.01%/day (17%) and price is 16.2% below its 52-week high (7%). FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_60d` | 0.01976 | 60-day volatility is 1.98%/day | -0.1206 | 48.6% | negative |
| `vol_20d` | 0.01014 | 20-day volatility is 1.01%/day | +0.0418 | 16.8% | positive |
| `dist_52w_high` | -0.1624 | price is 16.2% below its 52-week high | +0.0183 | 7.4% | positive |

### TCS — SELL

- **Probabilities**: SELL=0.268, HOLD=0.406, BUY=0.326 (confidence=0.268)
- **Explanation**: The model recommends SELL because 60-day volatility is 2.09%/day (23%), price is above its 20-day average (10%) and NIFTY 50 20-day trend is up (4%). (47% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_60d` | 0.02087 | 60-day volatility is 2.09%/day | +0.0287 | 22.7% | positive |
| `ma20` | 0.06071 | price is above its 20-day average | +0.0132 | 10.4% | positive |
| `nifty_ret_20d` | 0.05643 | NIFTY 50 20-day trend is up | +0.0045 | 3.5% | positive |

### INFY — SELL

- **Probabilities**: SELL=0.268, HOLD=0.407, BUY=0.325 (confidence=0.268)
- **Explanation**: The model recommends SELL because 60-day volatility is 2.14%/day (23%), price is above its 20-day average (10%) and NIFTY 50 20-day trend is up (4%). (47% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_60d` | 0.02136 | 60-day volatility is 2.14%/day | +0.0289 | 22.7% | positive |
| `ma20` | 0.05707 | price is above its 20-day average | +0.0132 | 10.4% | positive |
| `nifty_ret_20d` | 0.05643 | NIFTY 50 20-day trend is up | +0.0045 | 3.5% | positive |

### HDFCBANK — HOLD

- **Probabilities**: SELL=0.232, HOLD=0.484, BUY=0.284 (confidence=0.484)
- **Explanation**: The model recommends HOLD because trading volume is below its 20-day average (20%), price is 14.1% below its 52-week high (18%) and 60-day volatility is 1.64%/day (14%). FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_change_20d` | -0.7619 | trading volume is below its 20-day average | +0.0242 | 19.6% | positive |
| `dist_52w_high` | -0.1406 | price is 14.1% below its 52-week high | +0.0226 | 18.4% | positive |
| `vol_60d` | 0.01635 | 60-day volatility is 1.64%/day | -0.0177 | 14.3% | negative |

### ITC — SELL

- **Probabilities**: SELL=0.242, HOLD=0.460, BUY=0.298 (confidence=0.242)
- **Explanation**: The model recommends SELL because 60-day volatility is 1.67%/day (25%), price is above its 20-day average (4%) and NIFTY 50 20-day trend is up (3%). (54% of the model's reasoning rests on calendar or missing-data effects) FII/DII or news-sentiment inputs were unavailable for this date.

| Driver Feature | Value | Phrase | SHAP (raw margin) | Share (%) | Direction |
|---|---:|---|---:|---:|---|
| `vol_60d` | 0.01667 | 60-day volatility is 1.67%/day | +0.0288 | 24.6% | positive |
| `ma20` | 0.01661 | price is above its 20-day average | -0.0050 | 4.3% | negative |
| `nifty_ret_20d` | 0.05643 | NIFTY 50 20-day trend is up | +0.0041 | 3.5% | positive |
