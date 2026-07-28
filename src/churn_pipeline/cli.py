"""Command-line entry point.

Designed to be driven by a scheduler (cron, Airflow, Prefect, k8s CronJob).
Three subcommands:

    churn-pipeline ingest --data path/to/DATA.csv --as-of 2026-06-01
                          [--accounts path/to/ATB_ACCOUNTS.csv]
                          [--transactions path/to/JM.csv]
                          [--dry-run]

    churn-pipeline train  --as-of 2026-06-01
    churn-pipeline score  --as-of 2026-06-01   [--run-id <id>]

``ingest`` loads raw CSVs into analytics.customer_features for one snapshot.
``train`` runs a full timestamped training cycle and promotes the result.
``score`` applies an already-registered model to a snapshot. Exit code is
non-zero on any failure so the scheduler marks the task failed and alerts.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime

from .config import Config
from .data.extract import extract_snapshot
from .data.sources import SqlAnalyticsSource
from .etl.ingest import run_ingest
from .logging_setup import configure_logging, get_logger
from .pipeline import run_training
from .registry.registry import ModelRegistry
from .scoring import score as score_mod

log = get_logger("cli")


def _parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    return datetime.strptime(value, "%Y-%m-%d").date()


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Path to config.yaml")
    p.add_argument("--as-of", default=None,
                   help="Snapshot date YYYY-MM-DD (default: latest available)")
    p.add_argument("--log-level", default="INFO")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churn-pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Load CSV sources into analytics.customer_features")
    ingest_p.add_argument("--config", default=None, help="Path to config.yaml")
    ingest_p.add_argument("--data", required=True,
                          help="Customer/account master CSV (semicolon-separated)")
    ingest_p.add_argument("--accounts", default=None,
                          help="ATB account balance CSV (comma-separated)")
    ingest_p.add_argument("--transactions", default=None,
                          help="Journal des mouvements CSV (comma-separated)")
    ingest_p.add_argument("--as-of", required=True,
                          help="Snapshot date YYYY-MM-DD")
    ingest_p.add_argument("--dry-run", action="store_true",
                          help="Build features but skip writing to the database")
    ingest_p.add_argument("--log-level", default="INFO")

    train_p = sub.add_parser("train", help="Run a full training cycle")
    _add_common(train_p)
    train_p.add_argument("--no-promote", action="store_true",
                         help="Register the run but do not make it the production model")
    train_p.add_argument("--no-score", action="store_true",
                         help="Skip scoring the snapshot after training")

    score_p = sub.add_parser("score", help="Score a snapshot with a registered model")
    _add_common(score_p)
    score_p.add_argument("--run-id", default=None,
                         help="Model run id to use (default: current production model)")

    return parser


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    frame = run_ingest(
        cfg,
        data_path=args.data,
        snapshot=_parse_date(args.as_of),
        accounts_path=args.accounts,
        tx_path=args.transactions,
        dry_run=args.dry_run,
    )
    print(f"Ingested {len(frame):,} customers | snapshot {args.as_of} "
          f"| churn rate {frame['CHURN'].mean():.1%}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    run = run_training(
        cfg,
        as_of=_parse_date(args.as_of),
        score_after=not args.no_score,
        promote=not args.no_promote,
    )
    print(json.dumps(run.manifest, indent=2, default=str))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    source = SqlAnalyticsSource(cfg.database)
    snap = extract_snapshot(source, _parse_date(args.as_of))

    registry = ModelRegistry(cfg.registry)
    loaded = registry.load(args.run_id)
    scores = score_mod.score_frame(loaded, snap.frame, snap.as_of)
    if cfg.scoring.write_to_db:
        score_mod.write_scores_to_db(scores, cfg.database)
    print(scores.head(20).to_string(index=False))
    print(f"\nScored {len(scores):,} customers with model {loaded.run_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    try:
        if args.command == "ingest":
            return cmd_ingest(args)
        if args.command == "train":
            return cmd_train(args)
        if args.command == "score":
            return cmd_score(args)
    except Exception:  # noqa: BLE001 - top-level guard for the scheduler
        log.exception("Pipeline failed")
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
