"""
dags/nifty_premarket.py

Step 2.4-S11: Airflow 3 TaskFlow DAG for the pre-market NIFTY 50 forecast
pipeline running at 08:30 IST Monday-Friday.

Task graph:
  check_trading_day (ShortCircuit)
       |
  [load_macro, refresh_index] -> predict_nifty -> nifty_narrative (retries=0, non-fatal)
"""

from __future__ import annotations

import pendulum

from airflow.sdk import dag, get_current_context, task
from airflow.task.trigger_rule import TriggerRule
from airflow.timetables.trigger import CronTriggerTimetable

from src.alerts.notifier import notify
from src.pipeline.extract import is_trading_day
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _on_task_failure(context: dict) -> None:
    """Alert callback on upstream macro/model failures; never raises."""
    ti = context.get("task_instance")
    dag_run = context.get("dag_run")
    exception = context.get("exception")
    ds_str: str = context.get("ds", "unknown-date")
    task_id = ti.task_id if ti else "unknown-task"
    dag_id = dag_run.dag_id if dag_run else "nifty_premarket"
    notify(
        subject=f"[FAILED] {dag_id} / {task_id} -- {ds_str}",
        body=(
            f"Task {task_id!r} in DAG {dag_id!r} failed on {ds_str}.\n"
            f"Exception ({type(exception).__name__}): {exception}"
        ),
        level="error",
    )


@dag(
    dag_id="nifty_premarket",
    schedule=CronTriggerTimetable("30 8 * * 1-5", timezone="Asia/Kolkata"),
    start_date=pendulum.datetime(2026, 1, 1, tz="Asia/Kolkata"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": pendulum.duration(minutes=5),
        "on_failure_callback": _on_task_failure,
    },
    tags=["nse", "nifty", "premarket"],
    description="NIFTY 50 pre-market pipeline (08:30 IST): load_macro -> predict_nifty -> nifty_narrative.",
)
def nifty_premarket():
    """Pre-market NIFTY 50 forecasting and narrative DAG."""

    @task.short_circuit(task_id="check_trading_day")
    def check_trading_day() -> bool:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        is_open = is_trading_day(ds)
        logger.info("nifty_premarket check_trading_day: ds=%s is_trading_day=%s", ds, is_open)
        return is_open

    @task(task_id="load_macro")
    def run_load_macro() -> dict:
        from src.data_ingestion.load_macro import load_macro

        ctx = get_current_context()
        ds: str = ctx["ds"]
        summary = load_macro()
        if summary.get("failed_series"):
            raise RuntimeError(f"load_macro failed for ds={ds}: {summary['failed_series']}")
        return summary

    @task(task_id="fetch_fii_dii", retries=1)
    def run_fetch_fii_dii() -> dict:
        """Fetch latest NSE provisional FII/DII flows before pre-market prediction; non-fatal."""
        from datetime import date

        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.data_ingestion.load_fii_dii import fetch_nse_fii_dii_daily

            return fetch_nse_fii_dii_daily(as_of_date=date.fromisoformat(ds))
        except Exception as exc:
            notify(
                subject=f"[WARN] nifty_premarket / fetch_fii_dii -- {ds}",
                body=f"fetch_fii_dii raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"ds": ds, "status": "warn", "error": str(exc)}

    @task(task_id="refresh_index")
    def run_refresh_index() -> dict:
        from datetime import date, timedelta
        from src.data_ingestion.backfill_history import refresh_index_csv

        ctx = get_current_context()
        ds: str = ctx["ds"]
        prev_day = date.fromisoformat(ds) - timedelta(days=1)
        for _ in range(30):
            if is_trading_day(prev_day.isoformat()):
                break
            prev_day -= timedelta(days=1)
        else:
            raise RuntimeError(f"No previous trading day found within 30 days before {ds}")
        return refresh_index_csv(ds, required_date=prev_day.isoformat())

    @task(task_id="predict_nifty", trigger_rule=TriggerRule.NONE_FAILED)
    def run_predict_nifty(
        _macro_summary: dict,
        _index_summary: dict,
        _fii_dii_summary: dict,
    ) -> dict:
        from src.nifty.run_nifty import predict_nifty_for_ds

        ctx = get_current_context()
        ds: str = ctx["ds"]
        return predict_nifty_for_ds(ds)

    @task(task_id="nifty_narrative", retries=0, trigger_rule=TriggerRule.NONE_FAILED)
    def run_nifty_narrative(_pred_row: dict) -> dict:
        """Isolated LLM stage: failures notify via notify() but keep the DAG green."""
        ctx = get_current_context()
        ds: str = ctx["ds"]
        try:
            from src.llm.nifty_chain import narrate_nifty

            res = narrate_nifty(ds)
        except Exception as exc:
            notify(
                subject=f"[WARN] nifty_premarket / nifty_narrative -- {ds}",
                body=f"LLM nifty_narrative raised {type(exc).__name__}: {exc}",
                level="warning",
            )
            return {"trade_date": ds, "status": "failed", "errors": [str(exc)]}

        if res.get("status") != "ok":
            notify(
                subject=f"[WARN] nifty_premarket / nifty_narrative -- {ds}",
                body=f"nifty_narrative ended with status={res.get('status')}: {res.get('errors')}",
                level="warning",
            )
        return res

    gate = check_trading_day()
    macro_res = run_load_macro()
    index_res = run_refresh_index()
    fii_dii_res = run_fetch_fii_dii()
    pred_res = run_predict_nifty(macro_res, index_res, fii_dii_res)
    run_nifty_narrative(pred_res)
    gate >> [macro_res, index_res, fii_dii_res]


nifty_premarket()
