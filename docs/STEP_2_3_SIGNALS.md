# Step 2.3 — Signal Classifier, Risk Scorer & SHAP Explanations

End-to-end 5-day equity signal classification (`SELL=0`, `HOLD=1`, `BUY=2` at `±2.00%` threshold) over NIFTY 50 stocks using a causal 30-feature matrix, purged chronological validation (`SIGNAL_GAP_DAYS=5`), Optuna TPE tuning (`<= 2021-12-31`), one-vs-rest isotonic probability calibration, composite 0–100 risk scoring, raw-margin SHAP explanations, and TimescaleDB persistence (`trading_signals`).

## How to Run Each Script (In Order)

```bash
# 0. Database migrations (0005_fii_dii_flows + 0006_trading_signals)
alembic upgrade head

# S0. Data availability, sentiment coverage, and point-in-time audit
python -m src.signals.audit

# S1. Load FII/DII cash-market flow CSVs (usable from trade_date + 1)
python main.py load-fii-dii

# S3. Inspect 5-day signal labels and distribution
python -m src.signals.labels

# S4. Train & evaluate default balanced LightGBM vs 2022 validation + S4 baselines
python -m src.signals.run_baseline

# S5. Optuna TPE tuning on 3 purged expanding folds (label_end_date <= 2021-12-31)
python -m src.signals.tune --trials 40

# S6. Calibrated out-of-sample evaluation (frozen best_params.json)
python -m src.signals.run_signal_eval --year 2023
python -m src.signals.run_signal_eval --year all

# S7. Composite risk snapshot for a trading date
python -m src.signals.risk --ds 2026-12-04

# S8. Sample SHAP waterfall/global plots and plain-English explanations
python -m src.signals.explain --symbols RELIANCE TCS INFY HDFCBANK ITC

# S9. Daily production signal generation + TimescaleDB upsert
python main.py generate-signals --ds 2026-12-04
```

## Results Summary

### Data & Label Distribution (`reports/signals/data_audit.md`, `label_distribution.md`)
- **Universe**: 49 NIFTY 50 symbols with OHLCV (`LTIM`: 0 rows; `TMPV`: 285 total rows / 280 full-5d rows starting 2025).
- **Flows & Sentiment**: `fii_dii_flows` has `2,381` rows; `daily_sentiment` had `0` rows (`0.00%` coverage); `fundamentals` (`50` rows, `updated_at` `2026-11-08`) is latest-snapshot only and excluded from training features.
- **Labels (`117,236` total rows, `SIGNAL_HORIZON_DAYS=5`, `SIGNAL_THRESHOLD=±2.00%`)**: SELL `28,015` (`23.90%`), HOLD `54,861` (`46.80%`), BUY `34,360` (`29.31%`).

### 2022 Baseline Validation (`reports/signals/baseline_val.md`, `N = 11,523`)
| Model / Baseline | Accuracy | Balanced Acc | Macro-F1 | Multi-logloss | Pred SELL Ret | Pred HOLD Ret | Pred BUY Ret |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM (balanced) | 0.3535 | 0.3569 | 0.3516 | 1.1660 | +0.283% (4874) | -0.256% (3267) | +0.577% (3382) |
| LightGBM (unweighted) | 0.4019 | 0.3590 | 0.3466 | 1.1373 | +0.393% (2263) | -0.170% (6948) | +0.454% (2312) |
| Trend rule | 0.3147 | 0.2983 | 0.2984 | 23.6703 | +0.507% (2847) | +0.111% (4760) | +0.011% (3916) |
| Class-prior random | 0.3514 | 0.3367 | 0.3366 | 22.4024 | +0.127% (3010) | +0.157% (4954) | +0.112% (3559) |
| Always-HOLD | 0.4263 | 0.3333 | 0.1992 | 19.8157 | n/a (0) | +0.127% (11523) | n/a (0) |

### Purged Optuna Tuning (`reports/signals/tuning.md`, `N = 46,280`, `<= 2021-12-31`)
- **Best trial (#38, 40 trials, 3 folds, embargo=5d)**: mean Macro-F1 `0.3719` (`fold_std=0.0255`; folds `0.3502`, `0.4000`, `0.3654`).
- **S4 default params (same folds)**: mean Macro-F1 `0.3620` (`fold_std=0.0159`; folds `0.3492`, `0.3798`, `0.3568`).
- **Gain vs noise**: `+0.0099` gain does not exceed fold-to-fold std (`0.0255`).

### Out-of-Sample Calibrated Evaluation (`reports/signals/signal_summary.md` & `signal_test_{2023..2026}.md`)
| Year | Test Rows | Cal Accuracy | Cal Macro-F1 | Uncal Macro-F1 | Always-HOLD F1 | ECE Before | ECE After | Pred SELL Ret (Cal) | Pred BUY Ret (Cal) | Cal Spread (95% CI) | Uncal Spread (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2023 | 11,760 | 0.5454 | 0.2441 | 0.3527 | 0.2347 | 0.0420 | 0.0668 | n/a (0) | +2.179% (104) | n/a | -1.364% [-2.789%, +0.073%] (50d) |
| 2024 | 11,808 | 0.4756 | 0.2372 | 0.2339 | 0.2138 | 0.1131 | 0.0658 | n/a (0) | +1.705% (247) | n/a | n/a (0d) |
| 2025 | 11,952 | 0.5419 | 0.2400 | 0.3669 | 0.2344 | 0.1062 | 0.0670 | n/a (0) | +0.867% (74) | n/a | -0.374% [-1.171%, +0.526%] (42d) |
| 2026 YTD | 10,715 | 0.4599 | 0.2669 | 0.3502 | 0.2129 | 0.0407 | 0.0616 | +1.073% (18) | +1.932% (1,048) | +2.933% [+0.922%, +5.041%] (5d) | -0.202% [-0.842%, +0.383%] (109d) |

### Risk Snapshot (`reports/signals/risk_snapshot.md`, `as_of = 2026-12-04`)
- **49 symbols scored (`0` Unknown)**: High `9`, Medium `34`, Low `6` (`components_used = vol,beta,mdd`, sentiment missing).
- **Highest risk**: `TMPV` (`85.04`), `TECHM` (`82.73`), `ADANIENT` (`79.57`), `BAJFINANCE` (`71.95`), `M&M` (`71.67`).
- **Lowest risk**: `SUNPHARMA` (`19.25`), `CIPLA` (`21.46`), `DRREDDY` (`24.86`), `COALINDIA` (`25.82`), `APOLLOHOSP` (`26.53`).

## Honest Interpretation

- **No consistent directional edge across the tested years**: Across 2023–2025 (three full out-of-sample years) and 2026 YTD, there is no reliable out-of-sample BUY-minus-SELL edge.
- **Calibration collapses balanced minority predictions into HOLD**: Training with `class_weight="balanced"` lifts raw minority scores, but one-vs-rest isotonic calibration maps scores back to empirical `year-1` frequencies where HOLD dominates (`42.87%–54.33%`). Consequently, calibrated `argmax` issued `0` SELL calls across all of 2023, 2024, and 2025 (leaving calibrated BUY-minus-SELL spreads undefined).
- **Uncalibrated and isolated spreads do not beat chance**: Every computable uncalibrated BUY-minus-SELL 95% date-block bootstrap CI includes `0` (`2023`: `[-2.789%, +0.073%]`; `2025`: `[-1.171%, +0.526%]`; `2026`: `[-0.842%, +0.383%]`). The 2026 calibrated spread (`+2.933% [+0.922%, +5.041%]`) comes from only **5 paired dates** (`18` SELL predictions that still averaged `+1.073%`) and does not establish a general edge.
- **Tuning gain is within fold noise**: The 40-trial Optuna gain (`+0.0099`) is well below cross-fold standard deviation (`0.0255`).

## Known Limitations

- **Survivorship bias**: Trained and evaluated on the current NIFTY 50 constituent list (`LTIM` has 0 rows; `TMPV` starts `2025-10-14` post-demerger).
- **No point-in-time fundamentals**: P/E, P/B, ROE, and debt/equity are excluded because `fundamentals` stores only the latest overwritten snapshot (`2026-11-08`).
- **Limited FII/DII and sentiment coverage**: `daily_sentiment` is empty across the 2016–2026 historical panel (`0` rows), and FII/DII flow columns are `NaN` prior to the `2,381`-row cash-market window (producing missingness splits in SHAP).
- **No transaction costs in signal evaluation**: S4/S6 evaluations measure gross 5-day forward returns without brokerage, STT, slippage, or turnover drag.
- **Regime change across yearly refits**: Expanding-window training plus 1-year isotonic calibration lags abrupt market regime shifts (e.g., 2022 bear/chop vs 2023 bull vs 2026 volatility).

## Disclaimer

Every signal output and CLI table ends with `settings.SEBI_DISCLAIMER`:
> `This is not investment advice. AI predictions are probabilistic.`

## Interfaces for Step 2.4 (RAG + LLM)

- **TimescaleDB `trading_signals` table** ([0006_trading_signals.py](file:///home/darkknight007/Documents/StockX/migrations/versions/0006_trading_signals.py)):
  `(symbol TEXT, trade_date DATE, horizon_days INT, signal TEXT, confidence NUMERIC, p_sell NUMERIC, p_hold NUMERIC, p_buy NUMERIC, risk_score NUMERIC, risk_rating TEXT, drivers JSONB, explanation TEXT, model_version TEXT, created_at TIMESTAMPTZ)` with PK `(symbol, trade_date, horizon_days)` and CHECK constraints `signal IN ('BUY', 'HOLD', 'SELL')` and `risk_rating IN ('Low', 'Medium', 'High', 'Unknown')`.
- **Python `DataStore` API** ([data_store.py](file:///home/darkknight007/Documents/StockX/src/database/data_store.py)):
  - `store.get_latest_signals(symbol=None) -> pd.DataFrame`: returns the latest `trade_date` row per `(symbol, horizon_days)` including `signal`, `confidence`, `p_sell`/`p_hold`/`p_buy`, `risk_score`, `risk_rating`, `drivers` (top-3 JSON list of `{feature, value, shap, share_pct, direction}`), and plain-English `explanation` for grounding Step 2.4 LLM responses.
  - `store.upsert_signals(df) -> int`: idempotent `ON CONFLICT (symbol, trade_date, horizon_days) DO UPDATE`.
- **Signal Model Store** ([model_store.py](file:///home/darkknight007/Documents/StockX/src/signals/model_store.py)):
  - Saves `booster.txt`, `calibrators.pkl`, and `metadata.json` under `models/signals/<version>/`; `load_latest_signal_bundle()` restores the bundle within `SIGNAL_RETRAIN_MAX_AGE_DAYS` (`30`).
