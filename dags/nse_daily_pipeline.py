"""
dags/nse_daily_pipeline.py

Step 1.4-S7: Airflow 3 TaskFlow DAG for the NSE daily end-of-day pipeline.

Airflow version: 3.2.2 (pinned in docker/airflow/Dockerfile)
Imports:  All from airflow.sdk -- the unified public surface for DAG authoring
          in Airflow 3.  Legacy paths (airflow.decorators, airflow.models.dag,
          airflow.utils.dates) are intentionally avoided.

Schedule:  "15 16 * * 1-5"  (16:15 IST, Monday-Friday)
Timezone:  Asia/Kolkata
           Under Airflow 3s default CronTriggerTimetable, the DAG fires
           AT the cron moment, not one interval later.  Therefore:
             logical_date  = data_interval_start = 16:15 IST on the trading day
             {{ ds }}      = the YYYY-MM-DD string of that logical_date
           ANSWER: {{ ds }} IS the trading day -- not the previous day.
           (In Airflow 2 / CronDataIntervalTimetable, ds would have been the
           day BEFORE the trigger.  Airflow 3 fixes this.)

Task graph:
  check_trading_day (ShortCircuit)
       |
  +----+----------------------------------+
  T1 fetch_ohlcv  T2 fetch_fundamentals*  T3 fetch_news
  +----+----------------------------------+
       |  T4 compute_indicators (depends on T1 only)
  +----+---------------------------+
  T5 store   (trigger_rule=none_failed)
       |
  T6 update_redis

  * fetch_fundamentals runs only on Fridays; on other days it returns None.
    store uses trigger_rule="none_failed".

T7 (on_failure_callback):
  A trailing "one_failed" alert task is intentionally NOT used.
  Reason: if any preceding leaf succeeds after the failing task retries,
  Airflow marks the whole DagRun as SUCCESS, letting the alert tasks
  "one_failed" edge stay dormant -- the alert is silently dropped.
  Using on_failure_callback in default_args fires reliably on the failing
  task itself, independent of sibling outcomes.
"""

from __future__ import annotations

from datetime import date, timedelta

import pendulum

# ---------------------------------------------------------------------------
# Airflow 3 SDK imports -- verified against apache/airflow 3.2.2 docs
# ---------------------------------------------------------------------------
from airflow.sdk import dag, task, get_current_context
from airflow.timetables.trigger import CronTriggerTimetable
from airflow.task.trigger_rule import TriggerRule  # canonical path in Airflow 3.2.2

# ---------------------------------------------------------------------------
# Project imports (src/ and config/ are bind-mounted at /opt/airflow/ inside
# the container; PYTHONPATH=/opt/airflow is set in docker-compose.yml)
# ---------------------------------------------------------------------------
from src.pipeline.extract import (
    is_trading_day,
    fetch_ohlcv_task,
    fetch_fundamentals_task,
    fetch_news_task,
)
from src.pipeline.load import (
    compute_indicators_task,
    store_fundamentals_task,
    store_news_task,
    store_task,
    update_redis_task,
)
from src.alerts.notifier import notify, format_validation_failures
from src.quality.validators import DataQualityError
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# on_failure_callback (T7)
# ---------------------------------------------------------------------------

def _on_task_failure(context: dict) -> None:
    """
    Called by Airflow when any task in the DAG fails (registered via
    default_args so every task inherits it automatically).

    Builds a subject/body from the task-instance context and calls
    notify().  notify() is guaranteed never to raise, so this callback
    is safe to call from Airflows callback infrastructure.

    For DataQualityError failures, format_validation_failures() is called
    to include a structured breakdown of which checks failed.
    """
    ti = context.get("task_instance")
    dag_run = context.get("dag_run")
    exception = context.get("exception")

    # ds from the DAG run -- logical_date formatted as YYYY-MM-DD
    ds_str: str = context.get("ds", "unknown-date")

    task_id = ti.task_id if ti else "unknown-task"
    dag_id = dag_run.dag_id if dag_run else "unknown-dag"

    subject = f"[FAILED] {dag_id} / {task_id} -- {ds_str}"

    if isinstance(exception, DataQualityError):
        # DataQualityError carries a list of ValidationResult objects
        validation_results = getattr(exception, "results", [])
        body = format_validation_failures(validation_results, ds=ds_str)
        body += f"\n\nRaw exception: {exception}"
    else:
        body = (
            f"Task {repr(task_id)} in DAG {repr(dag_id)} failed on {ds_str}.\n"
            f"Exception ({type(exception).__name__}): {exception}"
        )

    notify(subject=subject, body=body, level="error")


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------

@dag(
    dag_id="nse_daily_pipeline",
    # CronTriggerTimetable: fires AT 16:15 IST; ds == trading day (Airflow 3).
    schedule=CronTriggerTimetable("15 16 * * 1-5", timezone="Asia/Kolkata"),
    start_date=pendulum.datetime(2026, 1, 1, tz="Asia/Kolkata"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": pendulum.duration(minutes=5),
        "on_failure_callback": _on_task_failure,
    },
    tags=["nse", "daily", "eod"],
    description=(
        "NSE daily end-of-day pipeline: OHLCV, fundamentals (Fridays), news, "
        "technical indicators, DB store, Redis cache."
    ),
)
def nse_daily_pipeline():
    """
    NSE daily end-of-day pipeline DAG.

    ds ({{ ds }}) is always obtained from the Airflow context.
    Never call datetime.today() / datetime.now() inside task functions.
    """

    # ------------------------------------------------------------------
    # check_trading_day -- short-circuits the entire DAG on weekends /
    # NSE holidays.  Returns True (proceed) or False (skip downstream).
    # ------------------------------------------------------------------
    @task.short_circuit(task_id="check_trading_day")
    def check_trading_day() -> bool:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        is_open = is_trading_day(ds)
        logger.info("check_trading_day: ds=%s is_trading_day=%s", ds, is_open)
        return is_open

    # ------------------------------------------------------------------
    # T1 -- fetch_ohlcv
    # Returns: str path to data/staging/{ds}/ohlcv.parquet
    # ------------------------------------------------------------------
    @task(task_id="fetch_ohlcv")
    def fetch_ohlcv() -> str:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return fetch_ohlcv_task(ds)

    # ------------------------------------------------------------------
    # T2 -- fetch_fundamentals (Fridays only)
    # Returns: str path on Fridays, or None on non-Friday days.
    # ------------------------------------------------------------------
    @task(task_id="fetch_fundamentals")
    def fetch_fundamentals() -> str | None:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        weekday = date.fromisoformat(ds).weekday()
        if weekday != 4:   # 0=Mon ... 4=Fri ... 6=Sun
            logger.info(
                "fetch_fundamentals: ds=%s weekday=%d -- skipping (not Friday)",
                ds, weekday,
            )
            return None
        return fetch_fundamentals_task(ds)

    # ------------------------------------------------------------------
    # T3 -- fetch_news
    # Returns: str path to data/staging/{ds}/news.json
    # ------------------------------------------------------------------
    @task(task_id="fetch_news")
    def fetch_news() -> str:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return fetch_news_task(ds)

    # ------------------------------------------------------------------
    # T4 -- compute_indicators (depends only on T1 / fetch_ohlcv)
    # Returns: str path to data/staging/{ds}/indicators.parquet
    # ------------------------------------------------------------------
    @task(task_id="compute_indicators")
    def compute_indicators(_ohlcv_path: str) -> str:
        # _ohlcv_path XCom from fetch_ohlcv establishes the dependency edge.
        # The underlying function re-reads the parquet via ds from context.
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return compute_indicators_task(ds)

    # ------------------------------------------------------------------
    # T5 -- store (core OHLCV + indicators ONLY; never blocked by optional
    # news RSS outages or Friday fundamentals 404s)
    # ------------------------------------------------------------------
    @task(task_id="store", trigger_rule=TriggerRule.NONE_FAILED)
    def store(
        _ohlcv_path: str,
        _indicators_path: str,
    ) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return store_task(ds, include_fundamentals=False, include_news=False)

    @task(task_id="store_fundamentals")
    def store_fundamentals(_fundamentals_path: str | None) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        if _fundamentals_path is None:
            return {"fundamentals": 0, "skipped": True}
        return store_fundamentals_task(ds)

    @task(task_id="store_news")
    def store_news(_news_path: str) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return store_news_task(ds)

    # ------------------------------------------------------------------
    # T6 -- update_redis
    # ------------------------------------------------------------------
    @task(task_id="update_redis")
    def update_redis(_store_counts: dict) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return update_redis_task(ds)

    # ------------------------------------------------------------------
    # Wire up the dependency graph
    # ------------------------------------------------------------------
    trading_gate = check_trading_day()

    ohlcv_path       = fetch_ohlcv()
    fundamentals_res = fetch_fundamentals()
    news_path        = fetch_news()

    # T4 depends on T1 (ohlcv must exist before computing indicators)
    indicators_path  = compute_indicators(ohlcv_path)

    # T5 stores core market data independently of news & fundamentals
    store_counts = store(
        _ohlcv_path=ohlcv_path,
        _indicators_path=indicators_path,
    )
    fund_store_res = store_fundamentals(fundamentals_res)
    news_store_res = store_news(news_path)

    # T6 depends on T5
    redis_res = update_redis(store_counts)

    # ------------------------------------------------------------------
    # T7..T14 -- Index refresh, FII/DII, EOD macro, NLP, RAG & ML/LLM
    # ------------------------------------------------------------------
    @task(task_id="fetch_fii_dii", retries=1)
    def fetch_fii_dii() -> dict:
        """Fetch latest NSE provisional FII/DII flows; warn without blocking pipeline."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.data_ingestion.load_fii_dii import fetch_nse_fii_dii_daily

            return fetch_nse_fii_dii_daily(as_of_date=date.fromisoformat(ds))
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / fetch_fii_dii -- {ds}",
                body=f"fetch_fii_dii raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "status": "warn", "error": str(exc)}

    @task(task_id="load_macro_eod", retries=1)
    def load_macro_eod() -> dict:
        """Refresh EOD macro series (overwrites any morning partial bars); non-fatal."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.data_ingestion.load_macro import load_macro

            return load_macro()
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / load_macro_eod -- {ds}",
                body=f"load_macro_eod raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "status": "warn", "error": str(exc)}

    @task(task_id="refresh_index")
    def refresh_index(_redis_res: dict) -> dict:
        from src.data_ingestion.backfill_history import refresh_index_csv

        ctx = get_current_context()
        ds: str = ctx["ds"]
        return refresh_index_csv(ds)

    @task(task_id="score_news", trigger_rule=TriggerRule.NONE_FAILED)
    def score_news(_idx_refresh_res: dict) -> dict:
        """Score unscored MongoDB news articles; warn without blocking signals."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.nlp.score_news import main as score_news_main

            return score_news_main([])
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / score_news -- {ds}",
                body=f"score_news raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "status": "warn", "error": str(exc)}

    @task(task_id="aggregate_sentiment", trigger_rule=TriggerRule.NONE_FAILED)
    def aggregate_sentiment(_score_res: dict) -> dict:
        """Aggregate daily sentiment for ds; warn without blocking signals."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.nlp.aggregate import main as aggregate_main

            return aggregate_main(["--ds", ds])
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / aggregate_sentiment -- {ds}",
                body=f"aggregate_sentiment raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "status": "warn", "error": str(exc)}

    @task(task_id="index_news", trigger_rule=TriggerRule.NONE_FAILED)
    def index_news(_agg_res: dict) -> dict:
        from config.settings import RAG_LOOKBACK_DAYS
        from src.rag.index_news import main as index_news_main

        ctx = get_current_context()
        ds: str = ctx["ds"]
        since_ds = (date.fromisoformat(ds) - timedelta(days=RAG_LOOKBACK_DAYS)).isoformat()
        rc = index_news_main(["--since", since_ds])
        if rc != 0:
            raise RuntimeError(f"index_news failed with exit code {rc} for ds={ds}")
        return {"ds": ds, "since": since_ds, "status": "ok"}

    @task(task_id="generate_signals", trigger_rule=TriggerRule.NONE_FAILED)
    def generate_signals(_agg_res: dict, _fii_dii_res: dict) -> dict:
        import pandas as pd

        from src.database.data_store import DataStore
        from src.signals.generate_signals import main as generate_signals_main

        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            with DataStore() as store:
                flows = store.get_fii_dii()
            if flows is None or flows.empty:
                notify(
                    subject=f"[WARN] nse_daily_pipeline / generate_signals -- {ds}",
                    body=f"FII/DII flows table is empty as of {ds}.",
                    level="warning",
                )
            else:
                newest = pd.to_datetime(flows["trade_date"]).dt.date.max()
                age_days = (date.fromisoformat(ds) - newest).days
                if age_days > 5:
                    notify(
                        subject=f"[WARN] nse_daily_pipeline / generate_signals -- {ds}",
                        body=f"FII/DII flows stale: newest trade_date={newest} ({age_days} days old > 5).",
                        level="warning",
                    )
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / generate_signals -- {ds}",
                body=f"Failed checking FII/DII freshness: {type(exc).__name__}: {exc}",
                level="warning",
            )

        rc = generate_signals_main(["--ds", ds])
        if rc != 0:
            raise RuntimeError(f"generate_signals failed with exit code {rc} for ds={ds}")
        return {"ds": ds, "status": "ok"}

    @task(task_id="predict_prices", trigger_rule=TriggerRule.NONE_FAILED)
    def predict_prices(_agg_res: dict) -> dict:
        from src.forecasting.predict_latest import main as predict_prices_main

        ctx = get_current_context()
        ds: str = ctx["ds"]
        rc = predict_prices_main(["--ds", ds])
        if rc not in (None, 0):
            raise RuntimeError(f"predict_prices failed with exit code {rc} for ds={ds}")
        return {"ds": ds, "status": "ok"}

    @task(task_id="analyze_all", retries=0, trigger_rule=TriggerRule.NONE_FAILED)
    def run_analyze_all(_sig_res: dict, _pred_res: dict, _idx_res: dict) -> dict:
        """Isolated LLM stage: failures notify via notify() but keep the DAG green."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.llm.analysis_chain import analyze_all

            summary = analyze_all(ds)
        except Exception as exc:
            notify(
                subject=f"[WARN] nse_daily_pipeline / analyze_all -- {ds}",
                body=f"LLM analyze_all raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "error": str(exc)}

        if summary.get("failed", 0) > 0:
            notify(
                subject=f"[WARN] nse_daily_pipeline / analyze_all -- {ds}",
                body=f"analyze_all finished with failed analyses: {summary}",
                level="warning",
            )
        return summary

    fii_dii_res = fetch_fii_dii()
    macro_res = load_macro_eod()
    idx_refresh_res = refresh_index(redis_res)
    score_res = score_news(idx_refresh_res)
    agg_res = aggregate_sentiment(score_res)
    idx_res = index_news(agg_res)
    sig_res = generate_signals(agg_res, fii_dii_res)
    pred_res = predict_prices(agg_res)
    run_analyze_all(sig_res, pred_res, idx_res)

    # Enforce that check_trading_day gates all parallel fetches
    trading_gate >> [ohlcv_path, fundamentals_res, news_path, fii_dii_res, macro_res]
    # Keep isolated branches referenced clearly
    _ = (fund_store_res, news_store_res, macro_res)


# Instantiate the DAG (required by Airflow DAG loader)
nse_daily_pipeline()
