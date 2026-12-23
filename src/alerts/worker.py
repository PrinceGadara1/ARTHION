"""
src/alerts/worker.py

Periodic alert evaluation and Web Push dispatch worker (B9).
Uses atomic compare-and-set claiming on ``price_alerts`` so concurrent workers
never double-send, drops HTTP 404/410 subscriptions, and re-queues alerts when
every delivery attempt is retryable/failed (up to ``MAX_ALERT_ATTEMPTS = 3``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
import math
import signal
import sys
from typing import Any

import pytz

from src.alerts.evaluator import build_payload, is_triggered
from src.alerts.sender import PushResult, send_push
from src.streaming.publisher import PRICE_KEY_PREFIX, is_nse_market_open
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_ALERT_ATTEMPTS = 3
_missing_price_logged: set[str] = set()

PushSender = Callable[[dict[str, Any], dict[str, Any], dict[str, str] | None], PushResult]


def _parse_fresh_price(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        price = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def run_once(
    store: Any,
    redis_client: Any,
    sender: PushSender,
    now: datetime | None = None,
    *,
    market_hours_only: bool = True,
    missing_logged: set[str] | None = None,
    vapid: dict[str, str] | None = None,
    max_attempts: int = MAX_ALERT_ATTEMPTS,
) -> dict[str, int]:
    """
    Evaluate all active alerts once against Redis ``price:{SYMBOL}`` keys.

    Safe to run concurrently across multiple processes because each triggered
    alert is claimed atomically via ``store.claim_alert()``.
    """
    summary = {
        "checked": 0,
        "triggered": 0,
        "sent": 0,
        "removed": 0,
        "requeued": 0,
        "no_subscriptions": 0,
        "skipped_claimed": 0,
        "missing_price": 0,
    }

    if market_hours_only and not is_nse_market_open(now):
        logger.debug("alert worker: NSE market closed — skipping cycle")
        return summary

    alerts = store.list_active_alerts()
    if not alerts:
        return summary

    by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for alert in alerts:
        sym = str(alert["symbol"]).strip().upper().removesuffix(".NS")
        by_symbol[sym].append(alert)

    logged_set = missing_logged if missing_logged is not None else _missing_price_logged

    for symbol, symbol_alerts in by_symbol.items():
        try:
            raw_price = redis_client.get(f"{PRICE_KEY_PREFIX}{symbol}")
        except Exception as exc:
            logger.warning("alert worker: Redis read failed for %s: %s", symbol, type(exc).__name__)
            summary["missing_price"] += len(symbol_alerts)
            continue

        price = _parse_fresh_price(raw_price)
        if price is None:
            if symbol not in logged_set:
                logger.info("alert worker: no fresh price for %s — skipping active alert(s)", symbol)
                logged_set.add(symbol)
            summary["missing_price"] += len(symbol_alerts)
            continue

        logged_set.discard(symbol)

        for alert in symbol_alerts:
            summary["checked"] += 1
            if not is_triggered(alert["direction"], float(alert["target_price"]), price):
                continue

            alert_id = int(alert["id"])
            user_id = int(alert["user_id"])
            claimed = store.claim_alert(alert_id, price, triggered_at=now)
            if claimed is None:
                summary["skipped_claimed"] += 1
                continue

            summary["triggered"] += 1
            subscriptions = store.list_push_subscriptions(user_id)
            if not subscriptions:
                summary["no_subscriptions"] += 1
                continue

            payload = build_payload(
                symbol,
                alert["direction"],
                float(alert["target_price"]),
                price,
                alert_id=alert_id,
            )

            sent_for_alert = 0
            removed_for_alert = 0
            failed_or_retryable = 0

            for sub in subscriptions:
                outcome = sender(sub, payload, vapid)
                if outcome == "ok":
                    store.mark_push_subscription_success(int(sub["id"]))
                    sent_for_alert += 1
                    summary["sent"] += 1
                elif outcome == "gone":
                    store.delete_push_subscription(user_id, sub["endpoint"])
                    removed_for_alert += 1
                    summary["removed"] += 1
                else:
                    # "retryable" or "failed"
                    failed_or_retryable += 1

            # Re-queue for retry if every attempted subscription failed/was retryable.
            if sent_for_alert == 0 and removed_for_alert == 0 and failed_or_retryable > 0:
                if store.requeue_alert(alert_id, max_attempts=max_attempts):
                    summary["requeued"] += 1
                    logger.info(
                        "alert worker: re-queued alert id=%s for retry (attempts=%s/%s)",
                        alert_id,
                        claimed.get("attempts"),
                        max_attempts,
                    )

    if summary["triggered"] or summary["removed"] or summary["requeued"]:
        logger.info("alert worker cycle: %s", summary)
    return summary


def run(
    *,
    interval_s: float = 60.0,
    market_hours_only: bool = True,
    once: bool = False,
) -> None:
    """Run ``run_once`` once or on an APScheduler interval with graceful shutdown."""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.interval import IntervalTrigger

    from config.settings import SCHEDULER_TIMEZONE
    from src.database import redis_cache
    from src.database.data_store import DataStore

    store = DataStore()
    redis_client = redis_cache.get_client()

    def _job() -> None:
        try:
            run_once(
                store,
                redis_client,
                send_push,
                market_hours_only=market_hours_only,
            )
        except Exception as exc:
            logger.error("alert worker job error: %s", exc)

    if once:
        logger.info("check-alerts: running once (market_hours_only=%s)", market_hours_only)
        _job()
        return

    tz = pytz.timezone(SCHEDULER_TIMEZONE)
    scheduler = BlockingScheduler(timezone=tz)
    scheduler.add_job(
        func=_job,
        trigger=IntervalTrigger(seconds=interval_s, timezone=tz),
        id="price_alert_worker",
        name="ARTHION Price Alert Worker",
        max_instances=1,
        coalesce=True,
    )

    def _shutdown(signum, frame):  # noqa: ANN001
        logger.info("Received signal %s — shutting down alert worker...", signum)
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        "Alert worker started (interval=%ss market_hours_only=%s)",
        interval_s,
        market_hours_only,
    )
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Alert worker stopped.")
