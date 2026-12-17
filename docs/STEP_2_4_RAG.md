# Step 2.4 — RAG + LLM Stock Analysis & NIFTY 50 Pre-Market Forecast

Step 2.4 adds grounded retrieval-augmented stock narratives (`stock_analysis`) and an honest pre-market NIFTY 50 next-day direction forecast + explanation (`nifty_predictions`), wired into Airflow 3 (`nse_daily_pipeline` and `nifty_premarket`).

---

## 1. How to Run Each Script in Order

```bash
# 0. Apply database migrations (0007_stock_analysis, 0008_macro_daily, 0009_nifty_predictions)
alembic upgrade head

# 1. Audit Mongo news corpus & embed/index chunks into Chroma (data/chroma, collection news_chunks)
python -m src.rag.audit_news
python main.py index-news

# 2. Run retrieval benchmark (reports/rag/retrieval_benchmark.md) & inspect grounded context
python -m src.rag.benchmark
python -m src.rag.context_builder --symbol RELIANCE --ds 2026-12-09

# 3. Smoke-test LLM client (optional live call) & run stock analysis chain
python -m src.llm.client --ping
python main.py analyze --symbol RELIANCE --ds 2026-12-09
python main.py analyze-all --ds 2026-12-09

# 4. Backfill/update macro series & inspect point-in-time NIFTY features
python main.py load-macro
python -m src.nifty.features_nifty --tail 5

# 5. Run NIFTY walk-forward evaluation (reports/nifty/nifty_eval.md) & daily prediction + narrative
python -m src.nifty.run_nifty
python main.py predict-nifty --ds 2026-12-09
python main.py nifty-narrative --ds 2026-12-09

# 6. Verify stack health
bash scripts/stack_health.sh
```

---

## 2. Evaluation Results (Copied from `reports/rag/` and `reports/nifty/`)

### Retrieval Benchmark (`reports/rag/retrieval_benchmark.md`, 42 articles, 30 queries)

| Chunk Size | Overlap | Text Mode | Chunks | Recall@1 | Recall@5 | Recall@10 | MRR | Median Latency (ms) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 16 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 78.7 |
| 128 | 16 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 80.9 |
| 256 | 32 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 83.1 |
| 256 | 32 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 79.1 |
| 512 | 50 | `headline_only` | 42 | 0.500 | 0.700 | 0.833 | 0.620 | 80.8 |
| 512 | 50 | `headline+summary` | 42 | 0.533 | 0.700 | 0.783 | 0.638 | 84.0 |

Chosen configuration: `size=512, overlap=50, text_mode=headline+summary` (`MRR=0.638, R@1=0.533, R@5=0.700, R@10=0.783`).

### NIFTY 50 Next-Day Direction OOS Evaluation (`reports/nifty/nifty_eval.md`, 2019–2026)

| Model | N | Accuracy | Bal Acc | ROC-AUC | Brier | Log-Loss | Acc - AlwaysUp (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBoost (calibrated) | 1957 | 0.5856 | 0.5735 | 0.5979 | 0.2440 | 0.6824 | +0.0470 [+0.0209, +0.0715] |
| XGBoost (raw) | 1957 | 0.5789 | 0.5607 | 0.6029 | 0.2408 | 0.6746 | +0.0404 [+0.0184, +0.0634] |
| Logistic Regression (scaled) | 1957 | 0.5841 | 0.5727 | 0.6041 | 0.2407 | 0.6760 | +0.0455 [+0.0189, +0.0736] |
| Previous-Day Direction | 1957 | 0.5462 | 0.5435 | 0.5435 | 0.2479 | 0.6889 | +0.0077 [-0.0210, +0.0383] |
| Always-Up | 1957 | 0.5386 | 0.5000 | 0.4832 | 0.2487 | 0.6906 | +0.0000 [+0.0000, +0.0000] |

Global SHAP top-3: `spx_ret_1d` (`0.26810`), `fii_z_5d` (`0.07626`), `dii_z_5d` (`0.02811`). Calibration ECE = `0.0437`.

---

## 3. Honest Limitations

1. **Short RSS text**: Corpus articles (`headline + summary`) are `<= 191` tokens (76.2% have empty `summary`, and 27/50 NIFTY tickers currently have zero articles in MongoDB), so all chunk sizes collapse to 1 chunk per article and RAG coverage per stock is sparse.
2. **Non-point-in-time fundamentals**: `fundamentals` stores only the latest `yfinance` snapshot (`point_in_time=False`), so historical backtests of the LLM context cannot reconstruct past P/E or ROE; fundamentals are labeled `point_in_time=False` in the prompt block.
3. **NIFTY edge & regime dependence**: Overall 2019–2026 accuracy (`58.56%`, driven largely by overnight `spx_ret_1d`) matches scaled Logistic Regression (`58.41%`) and varies sharply by year (`+14.92%` in 2022 vs `+0.80%` CI `[-4.42%, +6.43%]` in 2025 and `+3.91%` CI `[-6.52%, +14.36%]` in 2026). This does not represent guaranteed alpha and omits transaction/slippage costs.
4. **LLM cost, rate limits & validation failures**: Free-tier Gemini limits require pacing (`LLM_MIN_SECONDS_BETWEEN_CALLS=7s`) and a daily cap (`LLM_DAILY_MAX_CALLS=150`); responses that fail numeric grounding or direction checks after one retry are failed closed (`status='failed'`, no unvalidated prose stored).

---

## 4. Interfaces for Phase 3 / Step 3.1 (FastAPI)

Step 3.1 reads pre-computed, validated rows from TimescaleDB via `src/database/data_store.py` (`DataStore`), with only an explicit on-demand endpoint calling the LLM on the request path:

- **Tables**:
  - `stock_analysis` (`0007`): PK `(symbol, trade_date, prompt_version)` — validated LLM narrative (`macro_context`, `company_developments`, `risk_adjusted_view`, `key_risks`, `cited_articles`, `disclaimer`, `status`). Filter `status = 'ok'` for display.
  - `nifty_predictions` (`0009`): PK `(trade_date)` — `prob_up`, `prob_std`, `direction`, `confidence`, `drivers`, `narrative`, `model_version`.
  - `trading_signals` (`0006`): PK `(symbol, trade_date, horizon_days)` — quant `signal`, `confidence`, `p_sell/p_hold/p_buy`, `risk_score`, `risk_rating`, `drivers`, `explanation`.
- **`DataStore` getters**:
  - `DataStore.get_latest_analysis(symbol=None) -> pd.DataFrame`
  - `DataStore.get_latest_nifty_prediction(trade_date=None) -> pd.DataFrame`
  - `DataStore.get_latest_signals(symbol=None) -> pd.DataFrame`
  - `DataStore.get_latest_predictions(symbol=None, model_name=None) -> pd.DataFrame`
  - `DataStore.get_macro(series=None, start=None, end=None) -> pd.DataFrame`
