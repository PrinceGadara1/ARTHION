"""
tests/test_publisher.py

Offline unit tests for the Redis pub/sub price publisher (Step 3.2-S4).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
import json
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis
import redis

from config.settings import PRICE_TTL_SECONDS
from src.streaming.publisher import is_nse_market_open, publish_once, run

IST = ZoneInfo("Asia/Kolkata")


class _FakeSource:
    def __init__(self, responses: list[dict[str, dict[str, Any]] | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[str]] = []

    def fetch(self, symbols: Sequence[str]) -> dict[str, dict[str, Any]]:
        self.calls.append(list(symbols))
        item = self._responses.pop(0) if self._responses else {}
        if isinstance(item, Exception):
            raise item
        return item


def _next_message(pubsub, max_reads: int = 10):
    for _ in range(max_reads):
        msg = pubsub.get_message(timeout=1.0)
        if msg is None:
            return None
        if msg.get("type") == "message":
            return msg
    return None


def test_publish_once_reaches_subscriber_and_sets_cache_key() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    pubsub = fake_redis.pubsub()
    pubsub.subscribe("prices:RELIANCE")

    ts = "2026-12-18T10:00:00+00:00"
    source = _FakeSource([{"RELIANCE.NS": {"price": 1258.4, "ts": ts}}])

    count = publish_once(source, fake_redis, ["RELIANCE.NS"])
    assert count == 1

    msg = _next_message(pubsub)
    assert msg is not None
    assert msg["type"] == "message"
    assert msg["channel"] == "prices:RELIANCE"
    assert json.loads(msg["data"]) == {"symbol": "RELIANCE", "price": 1258.4, "ts": ts}

    assert fake_redis.get("price:RELIANCE") == "1258.4"
    assert 0 < fake_redis.ttl("price:RELIANCE") <= PRICE_TTL_SECONDS
    pubsub.close()


def test_publish_once_drops_nan_and_invalid_prices() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    pubsub = fake_redis.pubsub()
    pubsub.subscribe("prices:BAD", "prices:INF", "prices:NEG", "prices:GOOD")

    source = _FakeSource(
        [
            {
                "BAD": {"price": float("nan"), "ts": "2026-12-18T10:00:00+00:00"},
                "INF": {"price": float("inf"), "ts": "2026-12-18T10:00:00+00:00"},
                "NEG": {"price": -10.0, "ts": "2026-12-18T10:00:00+00:00"},
                "GOOD": {"price": 4000.5, "ts": "2026-12-18T10:00:00+00:00"},
            }
        ]
    )

    assert publish_once(source, fake_redis, ["BAD", "INF", "NEG", "GOOD"]) == 1
    assert fake_redis.get("price:BAD") is None
    assert fake_redis.get("price:INF") is None
    assert fake_redis.get("price:NEG") is None
    assert fake_redis.get("price:GOOD") == "4000.5"

    msg = _next_message(pubsub)
    assert msg is not None
    assert msg["channel"] == "prices:GOOD"
    assert _next_message(pubsub) is None
    pubsub.close()


def test_raising_source_and_redis_outage_do_not_kill_loop() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    source = _FakeSource(
        [
            RuntimeError("yfinance timeout"),
            {"TCS": {"price": 3950.0, "ts": "2026-12-18T10:01:00+00:00"}},
        ]
    )

    sleeps: list[float] = []
    total = run(
        source=source,
        redis_client=fake_redis,
        symbols=["TCS.NS"],
        interval_s=5,
        market_hours_only=False,
        max_cycles=2,
        sleep_fn=sleeps.append,
    )
    assert total == 1
    assert len(source.calls) == 2
    assert sleeps == [5]
    assert fake_redis.get("price:TCS") == "3950.0"

    # Simulate transient Redis error on cycle 1, recovery on cycle 2
    class _FlakyRedis:
        def __init__(self) -> None:
            self.real = fakeredis.FakeRedis(decode_responses=True)
            self.fail_once = True

        def pipeline(self, transaction: bool = False):
            if self.fail_once:
                self.fail_once = False
                raise redis.ConnectionError("redis down")
            return self.real.pipeline(transaction=transaction)

    flaky = _FlakyRedis()
    source2 = _FakeSource(
        [
            {"INFY": {"price": 1900.0, "ts": "2026-12-18T10:02:00+00:00"}},
            {"INFY": {"price": 1905.0, "ts": "2026-12-18T10:03:00+00:00"}},
        ]
    )
    total2 = run(
        source=source2,
        redis_client=flaky,
        symbols=["INFY.NS"],
        interval_s=1,
        market_hours_only=False,
        max_cycles=2,
        sleep_fn=lambda _s: None,
    )
    assert total2 == 1
    assert flaky.real.get("price:INFY") == "1905.0"


def test_market_hours_skips_fetch_when_closed() -> None:
    # Saturday 10:00 IST -> closed
    assert is_nse_market_open(datetime(2026, 12, 19, 10, 0, tzinfo=IST)) is False
    # Weekday before 09:15 IST -> closed
    assert is_nse_market_open(datetime(2026, 12, 18, 9, 14, tzinfo=IST)) is False
    # Weekday after 15:30 IST -> closed
    assert is_nse_market_open(datetime(2026, 12, 18, 15, 31, tzinfo=IST)) is False
    # Weekday holiday -> closed
    assert is_nse_market_open(
        datetime(2026, 12, 18, 10, 0, tzinfo=IST),
        holidays={"2026-12-18"},
    ) is False
    # Weekday trading hour -> open
    assert is_nse_market_open(
        datetime(2026, 12, 18, 10, 0, tzinfo=IST),
        holidays=set(),
    ) is True

    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    source = _FakeSource([{"RELIANCE": {"price": 1250.0, "ts": "2026-12-19T04:30:00+00:00"}}])

    total = run(
        source=source,
        redis_client=fake_redis,
        symbols=["RELIANCE.NS"],
        interval_s=1,
        market_hours_only=True,
        once=True,
        clock=lambda: datetime(2026, 12, 19, 10, 0, tzinfo=IST),
        sleep_fn=lambda _s: None,
    )
    assert total == 0
    assert source.calls == []


def test_publish_once_publishes_indices_and_drops_nan() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    pubsub = fake_redis.pubsub()
    pubsub.subscribe("prices:RELIANCE", "prices:NIFTY50", "prices:SENSEX")

    ts = "2026-12-18T10:00:00+00:00"
    stock_source = _FakeSource([{"RELIANCE.NS": {"price": 1258.4, "ts": ts}}])
    index_source = _FakeSource(
        [
            {
                "NIFTY50": {"price": 24500.25, "ts": ts},
                "SENSEX": {"price": float("nan"), "ts": ts},
            }
        ]
    )

    count = publish_once(
        stock_source,
        fake_redis,
        ["RELIANCE.NS"],
        index_source=index_source,
    )
    assert count == 2
    assert index_source.calls == [["NIFTY50", "SENSEX"]]

    assert fake_redis.get("price:RELIANCE") == "1258.4"
    assert fake_redis.get("price:NIFTY50") == "24500.25"
    assert 0 < fake_redis.ttl("price:NIFTY50") <= PRICE_TTL_SECONDS
    assert fake_redis.get("price:SENSEX") is None

    received = {}
    while (msg := _next_message(pubsub)) is not None:
        received[msg["channel"]] = json.loads(msg["data"])

    assert received == {
        "prices:RELIANCE": {"symbol": "RELIANCE", "price": 1258.4, "ts": ts},
        "prices:NIFTY50": {"symbol": "NIFTY50", "price": 24500.25, "ts": ts},
    }
    pubsub.close()


def test_failing_index_source_does_not_block_stocks_and_respects_market_hours() -> None:
    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    stock_source = _FakeSource(
        [{"TCS.NS": {"price": 4010.0, "ts": "2026-12-18T10:00:00+00:00"}}]
    )
    failing_index = _FakeSource([RuntimeError("index fetch boom")])

    count = publish_once(
        stock_source,
        fake_redis,
        ["TCS.NS"],
        index_source=failing_index,
    )
    assert count == 1
    assert fake_redis.get("price:TCS") == "4010.0"
    assert fake_redis.get("price:NIFTY50") is None

    # Outside market hours: neither stock nor index source is called.
    stock_source2 = _FakeSource([])
    index_source2 = _FakeSource([])
    total = run(
        source=stock_source2,
        index_source=index_source2,
        redis_client=fake_redis,
        symbols=["TCS.NS"],
        market_hours_only=True,
        once=True,
        clock=lambda: datetime(2026, 12, 19, 10, 0, tzinfo=IST),
        sleep_fn=lambda _s: None,
    )
    assert total == 0
    assert stock_source2.calls == []
    assert index_source2.calls == []
