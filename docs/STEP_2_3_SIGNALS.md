# Step 2.3 — Signal Classifier, Risk Scorer & SHAP Explanations

End-to-end 5-day equity signal classification (`SELL=0`, `HOLD=1`, `BUY=2` at `±2.00%` threshold) over NIFTY 50 stocks using a causal 30-feature matrix, purged chronological validation (`SIGNAL_GAP_DAYS=5`), Optuna TPE tuning (`<= 2021-12-31`), prior-shift + scalar temperature calibration (`prior_temp`) with lift-based signal selection, fail-closed 0–100 risk scoring, filtered SHAP explanations, and TimescaleDB persistence (`trading_signals`).

## How to Run Each Script (In Order)

```bash
# 0. Database migrations (0005_fii_dii_flows + 0006_trading_signals)
alembic upgrade head

# S0. Data availability, sentiment coverage, FII/DII coverage, and point-in-time audit
python -m src.signals.audit_signal_data

# F1/F2. Read-only full-history OHLCV scan + targeted glitch repair
python -m src.quality.scan_history
python -m src.data_ingestion.repair_symbol --symbol TECHM --start 2026-01-01 --drop-bad-days --apply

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
python -m src.signals.risk --ds 2026-12-09

# S8. Sample SHAP waterfall/global plots and plain-English explanations
python -m src.signals.explain --symbols RELIANCE TCS INFY HDFCBANK ITC

# S9. Daily production signal generation + TimescaleDB upsert
python main.py generate-signals --ds 2026-12-09
```

## Results Summary

### Data, OHLCV Scan & Label Distribution (`reports/signals/data_audit.md`, `ohlcv_scan.md`)
- **Universe**: 49 NIFTY 50 symbols with OHLCV (`117,477` rows after dropping `4` confirmed `TECHM` reversal glitches in F2; `LTIM`: 0 rows; `TMPV`: 285 total rows / 280 full-5d rows starting `2025-10-14`). `ONGC` 2026 low beta (`-0.01`) was verified genuine against `yfinance`.
- **Flows & Sentiment**: `fii_dii_flows` has `2,381` rows (`2014-01-01` to `2026-12-08`) with an `842`-trading-day gap (`2023-07-17` to `2026-10-08`), leaving `fii_net_5d`/`dii_net_5d` at `54.69%` non-NaN in `2023`, `0.00%` in `2024`–`2025`, and `5.27%` in `2026`; `daily_sentiment` has `0` rows (`0.00%` coverage); `fundamentals` (`50` rows, `updated_at` `2026-11-08`) is latest-snapshot only and excluded from training features.
- **Labels (`117,232` labeled rows post-F2 repair, `SIGNAL_HORIZON_DAYS=5`, `SIGNAL_THRESHOLD=±2.00%`)**: SELL `28,013` (`23.89%`), HOLD `54,861` (`46.80%`), BUY `34,358` (`29.31%`).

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
| Year | Rows | SELL% | BUY% | Collapse | Macro-F1 | Always-HOLD F1 | ECE Before | ECE After | Rank-IC (Dates) | Q5-Q1 Spread (Dates) | BUY-SELL Spread (Dates) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|
| 2023 | 11,760 | 38.4% | 48.2% | PASS | 0.2894 | 0.2347 | 0.0420 | 0.0871 | -0.0104 [-0.0292, +0.0091] (245d) | +0.001% [-0.250%, +0.245%] (245d) | -0.052% [-1.736%, +1.491%] (40d) |
| 2024 | 11,808 | 0.0% | 76.5% | FAIL | 0.2528 | 0.2138 | 0.1131 | 0.0996 | +0.0104 [-0.0173, +0.0368] (246d) | +0.184% [-0.049%, +0.420%] (246d) | n/a (0d) |
| 2025 | 11,952 | 16.6% | 35.0% | PASS | 0.4082 | 0.2344 | 0.1062 | 0.0787 | +0.0494 [+0.0258, +0.0741] (249d) | +0.329% [+0.110%, +0.557%] (249d) | +0.052% [-0.370%, +0.467%] (103d) |
| 2026 YTD | 10,715 | 1.8% | 18.5% | FAIL | 0.3034 | 0.2129 | 0.0417 | 0.0538 | +0.0158 [-0.0081, +0.0394] (223d) | +0.239% [+0.011%, +0.463%] (223d) | +0.216% [-0.951%, +1.483%] (36d) |

### Risk Snapshot (`reports/signals/risk_snapshot.md`, `as_of = 2026-12-09`)
- **49 symbols scored (`0` Unknown)**: High `8`, Medium `35`, Low `6` (`components_used = vol,beta,mdd`, sentiment missing). Fail-closed `suspect_data` guard marks any symbol with `|daily return| > 20%` in the 30d vol or 252d beta window as `Unknown`.
- **Highest risk**: `TMPV` (`84.28`), `ADANIENT` (`79.57`), `M&M` (`71.82`), `BAJFINANCE` (`71.58`), `INDUSINDBK` (`70.50`). (`TECHM` dropped from `82.73` to `40.96` Medium after F2 glitch removal.)
- **Lowest risk**: `SUNPHARMA` (`19.58`), `CIPLA` (`22.21`), `COALINDIA` (`25.69`), `DRREDDY` (`25.74`), `APOLLOHOSP` (`26.46`).

## Honest Interpretation

- **Lift-based decision rule (`prior_temp`) fixes the 2023/2025 SELL collapse, but regime shifts still break 2024 and 2026**: Replacing isotonic `argmax` with `prior_correct -> scalar T -> argmax(p_cal / priors)` raised Macro-F1 above Always-HOLD in all four years (`+0.0390` to `+0.1738`) and passed the `>= 3%` collapse check in `2023` (`38.4%` SELL / `48.2%` BUY) and `2025` (`16.6%` SELL / `35.0%` BUY). However, `2024` (`0.0%` SELL, `76.5%` BUY) and `2026` (`1.8%` SELL, `18.5%` BUY) still fail the collapse check.
- **No statistically reliable discrete BUY-minus-SELL spread, weak cross-sectional ranking edge in 2025–2026**: All computable discrete `BUY-minus-SELL` 95% CIs include `0` (`2023`: `[-1.736%, +1.491%]`; `2025`: `[-0.370%, +0.467%]`; `2026`: `[-0.951%, +1.483%]`). Ranking continuously by `edge = p_buy - p_sell` yields positive `Q5-Q1` spreads in `2025` (`+0.329% [+0.110%, +0.557%]`, `Rank-IC=+0.0494`) and `2026` (`+0.239% [+0.011%, +0.463%]`, `Rank-IC=+0.0158`), while `2023` (`-0.0104`) and `2024` (`+0.0104`) are indistinguishable from noise.
- **One-bar glitches distort risk dramatically unless repaired and guarded**: Before F2 repair, `4` `TECHM` reversal glitches inflated its 30d annualised volatility from `30.64%` to `330.03%` and its composite risk score from `40.96` (`Medium`) to `82.73` (`High`).
- **Tuning gain is within fold noise**: The 40-trial Optuna gain (`+0.0099`) is well below cross-fold standard deviation (`0.0255`).

## Known Limitations

- **Survivorship bias**: Trained and evaluated on the current NIFTY 50 constituent list (`LTIM` has 0 rows; `TMPV` starts `2025-10-14` post-demerger).
- **No point-in-time fundamentals**: P/E, P/B, ROE, and debt/equity are excluded because `fundamentals` stores only the latest overwritten snapshot (`2026-11-08`).
- **Era-missingness in FII/DII flows and empty sentiment**: `daily_sentiment` has `0` rows (`2016–2026`), and `fii_dii_flows` has an `842`-trading-day gap (`2023-07-17..2026-10-08`), making `fii_net_5d`/`dii_net_5d` `100%` NaN across `2024–2025`. Tree splits use that missingness as a regime proxy (`32%–76%` of raw `|SHAP|` on calendar/missing features in `explanations_sample.md`), which F4 filters from top-3 drivers and discloses via footnotes.
- **No transaction costs in signal evaluation**: S4/S6 evaluations measure gross 5-day forward returns without brokerage, STT, slippage, or turnover drag.
- **Regime change across yearly refits**: Expanding-window training plus 1-year temperature calibration lags abrupt market regime shifts (e.g., 2023–2024 bull run vs 2025–2026 volatility).

## Disclaimer

Every signal output and CLI table ends with `settings.SEBI_DISCLAIMER`:
> `This is not investment advice. AI predictions are probabilistic.`

## Interfaces for Step 2.4 (RAG + LLM)

- **TimescaleDB `trading_signals` table** ([migrations/versions/0006_trading_signals.py](../migrations/versions/0006_trading_signals.py)):
  `(symbol TEXT, trade_date DATE, horizon_days INT, signal TEXT, confidence NUMERIC, p_sell NUMERIC, p_hold NUMERIC, p_buy NUMERIC, risk_score NUMERIC, risk_rating TEXT, drivers JSONB, explanation TEXT, model_version TEXT, created_at TIMESTAMPTZ)` with PK `(symbol, trade_date, horizon_days)` and CHECK constraints `signal IN ('BUY', 'HOLD', 'SELL')` and `risk_rating IN ('Low', 'Medium', 'High', 'Unknown')`.
- **Python `DataStore` API** ([src/database/data_store.py](../src/database/data_store.py)):
  - `store.get_latest_signals(symbol=None) -> pd.DataFrame`: returns the latest `trade_date` row per `(symbol, horizon_days)` including `signal`, `confidence`, `p_sell`/`p_hold`/`p_buy`, `risk_score`, `risk_rating`, `drivers` (top-3 JSON list of `{feature, value, shap, share_pct, direction}`), and plain-English `explanation` for grounding Step 2.4 LLM responses.
  - `store.upsert_signals(df) -> int`: idempotent `ON CONFLICT (symbol, trade_date, horizon_days) DO UPDATE`.
- **Signal Model Store** ([src/signals/model_store.py](../src/signals/model_store.py)):
  - Saves `booster.txt`, `calibrators.pkl`, and `metadata.json` under `models/signals/<version>/`; `load_latest_signal_bundle()` restores the bundle within `SIGNAL_RETRAIN_MAX_AGE_DAYS` (`30`).
