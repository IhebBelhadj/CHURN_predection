"""ETL orchestration: CSV sources -> analytics.customer_features.

Idempotent: deletes any existing rows for the snapshot date before inserting,
so re-running the same period is safe.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from .. import schema
from ..config import Config
from ..logging_setup import get_logger
from .readers import read_accounts, read_data, read_transactions
from .transforms import build_snapshot

# Columns that land in analytics.customer_features — everything else is dropped.
_DB_COLUMNS = ["snapshot_date", schema.ID_COLUMN, schema.TARGET, *schema.ALL_FEATURES]

log = get_logger("etl.ingest")


def run_ingest(
    cfg: Config,
    data_path: str | Path,
    snapshot: date,
    accounts_path: str | Path | None = None,
    tx_path: str | Path | None = None,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Read CSVs, build features, write one snapshot to the database.

    Returns the assembled feature frame regardless of ``dry_run``.
    """
    log.info("Reading customer/account master: %s", data_path)
    data = read_data(data_path)
    log.info("  %d account rows, %d unique customers",
             len(data), data["CUSTOMER_NO"].nunique())

    accounts = None
    if accounts_path:
        log.info("Reading ATB accounts: %s", accounts_path)
        accounts = read_accounts(accounts_path)
        log.info("  %d account balance rows", len(accounts))

    tx = None
    if tx_path:
        log.info("Reading transactions: %s", tx_path)
        tx = read_transactions(tx_path)
        log.info("  %d transaction rows", len(tx))

    log.info("Building feature snapshot for %s", snapshot)
    frame = build_snapshot(data, accounts, tx, snapshot)
    log.info("  %d customer rows assembled | churn rate: %.1f%%",
             len(frame), frame["CHURN"].mean() * 100)

    if dry_run:
        log.info("Dry run — skipping database write")
        return frame

    _write_to_db(frame, cfg, snapshot)
    return frame


def _write_to_db(frame: pd.DataFrame, cfg: Config, snapshot: date) -> None:
    from sqlalchemy import create_engine, text

    engine = create_engine(cfg.database.url, connect_args=cfg.database.connect_args,
                           pool_pre_ping=True)
    schema = cfg.database.source_schema or None
    table = cfg.database.source_table
    qualified = f"{schema}.{table}" if schema else table

    with engine.begin() as conn:
        deleted = conn.execute(
            text(f"DELETE FROM {qualified} WHERE snapshot_date = :snap"),
            {"snap": str(snapshot)},
        ).rowcount
        if deleted:
            log.info("Removed %d existing rows for snapshot %s", deleted, snapshot)

        frame.to_sql(
            table, conn,
            schema=schema,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=500,
        )
    log.info("Wrote %d rows to %s (snapshot %s)", len(frame), qualified, snapshot)
