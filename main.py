"""
main.py

Orchestrates the full Step 1.1 pipeline: download -> compute -> summarize.
Also exposes database and pipeline sub-commands:

    python main.py                   — run the default download + compute pipeline
    python main.py load-db           — bulk-load raw CSVs + news snapshot into DB
    python main.py init-db           — ensure MongoDB indexes exist (safe to re-run)
    python main.py load-fundamentals — fetch yfinance fundamentals for NIFTY 50 and upsert
    python main.py run-pipeline      — execute all pipeline stages once (Step 1.4)
    python main.py start-scheduler   — run the cron scheduler in the foreground (Step 1.4)
    python main.py start-scheduler --once — run pipeline once then exit (Step 1.4)
    python main.py score-news        — bulk-score unscored Mongo news articles (Step 2.1)
    python main.py compute-sentiment — aggregate daily recency-weighted sentiment (Step 2.1)
    python main.py predict-prices    — train final models & upsert next-day predictions (Step 2.2)
    python main.py load-fii-dii      — load FII/DII cash-market CSVs into TimescaleDB (Step 2.3)
    python main.py generate-signals  — generate daily trading signals & risk ratings (Step 2.3)
    python main.py index-news        — embed & index Mongo news chunks into Chroma (Step 2.4)
    python main.py analyze           — run grounded LLM analysis for one stock (Step 2.4)
    python main.py analyze-all       — run grounded LLM analysis across signaled stocks (Step 2.4)
    python main.py load-macro        — load daily macro series into macro_daily (Step 2.4)
    python main.py predict-nifty     — predict next-day NIFTY 50 direction for --ds (Step 2.4)
    python main.py nifty-narrative   — generate plain-English narrative for --ds (Step 2.4)
    python main.py set-tier          — set a user's tier to free or premium (Step 3.2)
    python main.py stream-prices     — publish live prices to Redis pub/sub (Step 3.2)
    python main.py data-status       — read-only freshness & gap report across all stores
"""

import sys

from src.data_ingestion.download_nifty50 import download_all
from src.analytics.compute_indicators import run as compute_indicators_run
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Default locations — kept in sync with config/settings.py path conventions.
_RAW_CSV_DIR   = "data/raw"
_SNAPSHOT_DIR  = "data/snapshots"


def cmd_default():
    """Download OHLCV data from yfinance and compute technical indicators."""
    logger.info("########## NIFTY 50 Data Explorer — Step 1.1 ##########")

    logger.info("Stage 1/2: downloading raw OHLCV data...")
    results = download_all()
    succeeded = sum(1 for v in results.values() if v > 0)

    if succeeded == 0:
        logger.error("All downloads failed. Check network access and yfinance status. Aborting.")
        return

    logger.info(f"Stage 1/2 complete: {succeeded}/{len(results)} tickers downloaded.")

    logger.info("Stage 2/2: computing indicators and building summary outputs...")
    compute_indicators_run()

    logger.info("########## Pipeline finished ##########")


def cmd_load_db():
    """Bulk-load raw OHLCV CSVs and news snapshots into TimescaleDB and MongoDB."""
    import glob
    from pathlib import Path

    from src.data_ingestion.load_to_db import load_ohlcv_from_csv_dir, load_news_from_snapshot

    logger.info("########## load-db: bulk-loading disk data into databases ##########")

    # --- Stage 1: OHLCV CSVs → TimescaleDB ---
    logger.info("Stage 1/2: loading OHLCV CSVs from %s ...", _RAW_CSV_DIR)
    per_symbol = load_ohlcv_from_csv_dir(_RAW_CSV_DIR)
    total_inserted = sum(per_symbol.values())
    logger.info(
        "Stage 1/2 complete: %d symbols, %d new rows inserted into ohlcv",
        len(per_symbol),
        total_inserted,
    )

    # --- Stage 2: news snapshots → MongoDB ---
    logger.info("Stage 2/2: loading news snapshots from %s ...", _SNAPSHOT_DIR)
    snapshot_files = sorted(Path(_SNAPSHOT_DIR).glob("*.json"))
    if not snapshot_files:
        logger.warning("No snapshot JSON files found in %s — skipping news load", _SNAPSHOT_DIR)
    else:
        total_news = 0
        for snap_file in snapshot_files:
            n = load_news_from_snapshot(snap_file)
            total_news += n
        logger.info("Stage 2/2 complete: %d new news articles inserted", total_news)

    logger.info("########## load-db finished ##########")


def cmd_init_db():
    """Ensure all required MongoDB indexes exist (idempotent)."""
    from src.data_ingestion.load_to_db import init_mongo_indexes

    logger.info("########## init-db: ensuring database indexes ##########")
    init_mongo_indexes()
    logger.info("########## init-db finished ##########")


def cmd_load_fundamentals():
    """Fetch yfinance fundamental metrics for all NIFTY 50 tickers and upsert into DB."""
    from src.data_ingestion.fetch_fundamentals import fetch_and_store_fundamentals

    logger.info("########## load-fundamentals: fetching fundamental metrics ##########")
    upserted = fetch_and_store_fundamentals()
    logger.info("########## load-fundamentals finished — %d rows upserted ##########", upserted)


def cmd_run_pipeline():
    """
    Step 1.4: execute all pipeline stages once and exit.

    Useful for manual runs or one-off cron invocations outside APScheduler.
    Example crontab line (runs at 06:30 IST every weekday):
        30 1 * * 1-5  /path/to/.venv/bin/python /path/to/main.py run-pipeline
    """
    from src.pipeline.pipeline_runner import run_full_pipeline

    logger.info("########## run-pipeline: single pipeline execution ##########")
    summary = run_full_pipeline()
    errors = [k for k, v in summary.items() if isinstance(v, str) and v.startswith("ERROR")]
    if errors:
        logger.error("Pipeline finished with errors in stages: %s", errors)
    else:
        logger.info("########## run-pipeline finished — all stages OK ##########")


def cmd_start_scheduler():
    """
    Step 1.4: start the APScheduler cron daemon.  Runs in the foreground.
    Pass --once to execute immediately and exit (useful for testing the
    scheduler wiring without waiting for the cron trigger).
    """
    import sys
    from src.pipeline.scheduler import start

    run_once = "--once" in sys.argv
    logger.info("########## start-scheduler (run_once=%s) ##########", run_once)
    start(run_once=run_once)


def cmd_score_news():
    """Step 2.1: bulk-score unscored MongoDB news articles with VADER and/or FinBERT."""
    from src.nlp.score_news import main as score_news_main

    logger.info("########## score-news: bulk sentiment scoring ##########")
    score_news_main(sys.argv[2:], prog="python main.py score-news")
    logger.info("########## score-news finished ##########")


def cmd_compute_sentiment():
    """Step 2.1: compute recency-weighted daily sentiment per symbol and upsert into TimescaleDB."""
    from src.nlp.aggregate import main as aggregate_main

    logger.info("########## compute-sentiment: daily sentiment aggregation ##########")
    aggregate_main(sys.argv[2:], prog="python main.py compute-sentiment")
    logger.info("########## compute-sentiment finished ##########")


def cmd_predict_prices():
    """Step 2.2: train final XGBoost & PriceLSTM as-of --ds and upsert predictions."""
    from src.forecasting.predict_latest import main as predict_main

    logger.info("########## predict-prices: daily price prediction ##########")
    predict_main(sys.argv[2:], prog="python main.py predict-prices")
    logger.info("########## predict-prices finished ##########")


def cmd_load_fii_dii():
    """Step 2.3: load FII/DII cash-market flow CSVs into TimescaleDB."""
    from src.data_ingestion.load_fii_dii import main as load_fii_dii_main

    logger.info("########## load-fii-dii: loading FII/DII CSV flows ##########")
    load_fii_dii_main(sys.argv[2:], prog="python main.py load-fii-dii")
    logger.info("########## load-fii-dii finished ##########")


def cmd_generate_signals():
    """Step 2.3: generate daily calibrated signals, risk ratings, and SHAP explanations."""
    from src.signals.generate_signals import main as generate_signals_main

    logger.info("########## generate-signals: daily trading signals ##########")
    rc = generate_signals_main(sys.argv[2:], prog="python main.py generate-signals")
    if rc != 0:
        sys.exit(rc)
    logger.info("########## generate-signals finished ##########")


def cmd_index_news():
    """Step 2.4: embed and index MongoDB news articles into ChromaDB."""
    from src.rag.index_news import main as index_news_main

    logger.info("########## index-news: embedding and indexing news chunks ##########")
    rc = index_news_main(sys.argv[2:], prog="python main.py index-news")
    if rc != 0:
        sys.exit(rc)
    logger.info("########## index-news finished ##########")


def cmd_analyze():
    """Step 2.4: run grounded LLM analysis for a single symbol on --ds."""
    import argparse

    from config.settings import SEBI_DISCLAIMER
    from src.llm.analysis_chain import analyze_symbol

    parser = argparse.ArgumentParser(prog="python main.py analyze")
    parser.add_argument("--symbol", required=True, type=str, help="NSE ticker (e.g. RELIANCE)")
    parser.add_argument("--ds", required=True, type=str, help="As-of date (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true", help="Bypass Redis cache")
    args = parser.parse_args(sys.argv[2:])

    logger.info("########## analyze: %s on %s (force=%s) ##########", args.symbol, args.ds, args.force)
    res = analyze_symbol(args.symbol, args.ds, force=args.force)
    cache_tag = "cached" if res.cached else "fresh"
    print(
        f"symbol={res.symbol} ds={res.trade_date} status={res.status} ({cache_tag}) "
        f"stance={res.stance} confidence_pct={res.confidence_pct} "
        f"tokens_in={res.tokens_in} tokens_out={res.tokens_out} hash={res.input_hash[:12]}"
    )
    if res.status == "ok":
        print(f"\n[Macro]\n{res.macro_context}")
        print(f"\n[Company Developments]\n{res.company_developments}")
        print(f"\n[Risk-Adjusted View]\n{res.risk_adjusted_view}")
        if res.key_risks:
            print(f"\n[Key Risks] {res.key_risks}")
        if res.cited_articles:
            print(f"[Citations] {res.cited_articles}")
    elif res.errors:
        print(f"errors={res.errors}")
    print(res.disclaimer or SEBI_DISCLAIMER)


def cmd_analyze_all():
    """Step 2.4: run grounded LLM analysis for all symbols with a signal on --ds."""
    import argparse

    from config.settings import SEBI_DISCLAIMER
    from src.llm.analysis_chain import analyze_all

    parser = argparse.ArgumentParser(prog="python main.py analyze-all")
    parser.add_argument("--ds", required=True, type=str, help="As-of date (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true", help="Bypass Redis cache")
    args = parser.parse_args(sys.argv[2:])

    logger.info("########## analyze-all: %s (force=%s) ##########", args.ds, args.force)
    summary = analyze_all(args.ds, force=args.force)
    print(
        f"ds={args.ds} ok={summary['ok']} failed={summary['failed']} "
        f"skipped={summary['skipped']} cached={summary['cached']} "
        f"tokens_in={summary['tokens_in']} tokens_out={summary['tokens_out']}"
    )
    print(SEBI_DISCLAIMER)


def cmd_load_macro():
    """Step 2.4: load macro series (SPX, INDIAVIX, USDINR, BRENT) into TimescaleDB."""
    from src.data_ingestion.load_macro import main as load_macro_main

    logger.info("########## load-macro: loading daily macro series ##########")
    rc = load_macro_main(sys.argv[2:], prog="python main.py load-macro")
    if rc != 0:
        sys.exit(rc)
    logger.info("########## load-macro finished ##########")


def cmd_predict_nifty():
    """Step 2.4: predict next-day NIFTY 50 direction for trading day --ds."""
    import argparse

    from config.settings import SEBI_DISCLAIMER
    from src.nifty.run_nifty import predict_nifty_for_ds

    parser = argparse.ArgumentParser(prog="python main.py predict-nifty")
    parser.add_argument("--ds", required=True, type=str, help="Predicted trading day T (YYYY-MM-DD)")
    args = parser.parse_args(sys.argv[2:])

    logger.info("########## predict-nifty: %s ##########", args.ds)
    try:
        row = predict_nifty_for_ds(args.ds)
    except ValueError as exc:
        logger.error("predict-nifty refused for %s: %s", args.ds, exc)
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(
        f"trade_date={row['trade_date']} direction={row['direction']} "
        f"prob_up={row['prob_up']:.4f} prob_std={row['prob_std']:.4f} "
        f"confidence={row['confidence']:.4f} model={row['model_version']}"
    )
    print(f"drivers={row['drivers']}")
    print(SEBI_DISCLAIMER)


def cmd_nifty_narrative():
    """Step 2.4: generate plain-English narrative for NIFTY prediction on --ds."""
    import argparse

    from config.settings import SEBI_DISCLAIMER
    from src.llm.nifty_chain import narrate_nifty

    parser = argparse.ArgumentParser(prog="python main.py nifty-narrative")
    parser.add_argument("--ds", required=True, type=str, help="Predicted trading day T (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true", help="Bypass Redis cache")
    args = parser.parse_args(sys.argv[2:])

    logger.info("########## nifty-narrative: %s (force=%s) ##########", args.ds, args.force)
    res = narrate_nifty(args.ds, force=args.force)
    cache_tag = "cached" if res.get("cached") else "fresh"
    print(
        f"trade_date={res['trade_date']} status={res['status']} ({cache_tag}) "
        f"tokens_in={res['tokens_in']} tokens_out={res['tokens_out']}"
    )
    if res.get("narrative"):
        nar = res["narrative"]
        print(f"headline={nar['headline']}")
        print(f"explanation={nar['explanation']}")
        print(f"caveat={nar['caveat']}")
        print(nar.get("disclaimer", SEBI_DISCLAIMER))
    else:
        print(f"errors={res.get('errors')}")
        print(SEBI_DISCLAIMER)


def cmd_set_tier():
    """Step 3.2: set a user's subscription tier ('free' or 'premium')."""
    import argparse

    from src.database.data_store import DataStore

    parser = argparse.ArgumentParser(prog="python main.py set-tier")
    parser.add_argument("--email", required=True, type=str, help="User email address")
    parser.add_argument(
        "--tier",
        required=True,
        choices=("free", "premium"),
        type=str,
        help="Target tier ('free' or 'premium')",
    )
    args = parser.parse_args(sys.argv[2:])

    email = args.email.strip().lower()
    logger.info("########## set-tier: %s -> %s ##########", email, args.tier)
    with DataStore() as store:
        updated = store.set_user_tier(email, args.tier)
    if updated:
        print(f"updated {email} -> {args.tier}")
    else:
        print("no such user")


def cmd_gen_vapid():
    """Generate a new VAPID P-256 key pair for Web Push and print .env instructions."""
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid
    from py_vapid.utils import b64urlencode

    vapid = Vapid()
    vapid.generate_keys()
    public_key = b64urlencode(
        vapid.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    )
    private_key = b64urlencode(
        vapid.private_key.private_numbers().private_value.to_bytes(32, "big")
    )
    print("Paste the following lines into your .env file (keep VAPID_PRIVATE_KEY secret):")
    print(f"VAPID_PUBLIC_KEY={public_key}")
    print(f"VAPID_PRIVATE_KEY={private_key}")
    print("VAPID_SUBJECT=mailto:you@example.com")


def cmd_stream_prices():
    """Step 3.2: poll live prices and publish them to Redis pub/sub channels."""
    import argparse

    from config.settings import STREAM_POLL_SECONDS
    from src.streaming.publisher import run as run_publisher

    parser = argparse.ArgumentParser(prog="python main.py stream-prices")
    parser.add_argument("--once", action="store_true", help="Publish one cycle and exit")
    parser.add_argument(
        "--interval",
        type=float,
        default=STREAM_POLL_SECONDS,
        help="Polling interval in seconds",
    )
    parser.add_argument(
        "--always",
        action="store_true",
        help="Ignore NSE market-hours guard (for demos)",
    )
    args = parser.parse_args(sys.argv[2:])

    logger.info(
        "########## stream-prices (once=%s interval=%s always=%s) ##########",
        args.once,
        args.interval,
        args.always,
    )
    run_publisher(
        interval_s=args.interval,
        market_hours_only=not args.always,
        once=args.once,
    )


def cmd_check_alerts():
    """B9: periodically evaluate active price alerts and send Web Push notifications."""
    import argparse

    from src.alerts.worker import run as run_alert_worker

    parser = argparse.ArgumentParser(prog="python main.py check-alerts")
    parser.add_argument("--once", action="store_true", help="Evaluate alerts once and exit")
    parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
        help="Evaluation interval in seconds (default: 60)",
    )
    parser.add_argument(
        "--always",
        action="store_true",
        help="Ignore NSE market-hours guard (for demos)",
    )
    args = parser.parse_args(sys.argv[2:])

    logger.info(
        "########## check-alerts (once=%s interval=%s always=%s) ##########",
        args.once,
        args.interval,
        args.always,
    )
    run_alert_worker(
        interval_s=args.interval,
        market_hours_only=not args.always,
        once=args.once,
    )


def cmd_data_status():
    """Read-only freshness, gap, and integrity audit across all data stores."""
    import argparse
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    from src.sync.status import collect_data_status, exit_code_for_status, format_report

    parser = argparse.ArgumentParser(prog="python main.py data-status")
    parser.add_argument(
        "--as-of",
        dest="as_of",
        type=date.fromisoformat,
        default=None,
        help="Evaluate freshness as of YYYY-MM-DD (end of day)",
    )
    args = parser.parse_args(sys.argv[2:])

    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    ref_date, expected_date, rows = collect_data_status(
        now_ist=now_ist,
        as_of=args.as_of,
    )
    print(format_report(rows, reference_date=ref_date, expected_date=expected_date))
    code = exit_code_for_status(rows)
    if code != 0:
        sys.exit(code)


_COMMANDS = {
    "load-db":           cmd_load_db,
    "init-db":           cmd_init_db,
    "load-fundamentals": cmd_load_fundamentals,
    "run-pipeline":      cmd_run_pipeline,
    "start-scheduler":   cmd_start_scheduler,
    "score-news":        cmd_score_news,
    "compute-sentiment": cmd_compute_sentiment,
    "predict-prices":    cmd_predict_prices,
    "load-fii-dii":      cmd_load_fii_dii,
    "generate-signals":  cmd_generate_signals,
    "index-news":        cmd_index_news,
    "analyze":           cmd_analyze,
    "analyze-all":       cmd_analyze_all,
    "load-macro":        cmd_load_macro,
    "predict-nifty":     cmd_predict_nifty,
    "nifty-narrative":   cmd_nifty_narrative,
    "set-tier":          cmd_set_tier,
    "gen-vapid":         cmd_gen_vapid,
    "check-alerts":      cmd_check_alerts,
    "stream-prices":     cmd_stream_prices,
    "data-status":       cmd_data_status,
}


def main():
    if len(sys.argv) > 1:
        cmd_name = sys.argv[1]
        if cmd_name in _COMMANDS:
            _COMMANDS[cmd_name]()
        else:
            logger.error(
                "Unknown command '%s'. Available: %s",
                cmd_name,
                ", ".join(_COMMANDS),
            )
            sys.exit(1)
    else:
        cmd_default()


if __name__ == "__main__":
    main()
