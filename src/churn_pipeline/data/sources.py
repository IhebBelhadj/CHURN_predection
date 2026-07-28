"""Data sources.

A ``DataSource`` knows how to (a) list the snapshot dates available in the
cleaned analytics store and (b) return the full customer-feature table for a
given snapshot. The pipeline depends only on this interface, so swapping the
warehouse, or injecting a fixture in tests, is a one-line change.

The SQLAlchemy import is deferred into ``SqlAnalyticsSource`` so the rest of
the package -- and the unit tests -- never require a database driver to be
installed.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import TYPE_CHECKING

import pandas as pd

from ..config import DatabaseConfig
from ..exceptions import DataExtractionError
from ..logging_setup import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from sqlalchemy.engine import Engine

log = get_logger("data.sources")


class DataSource(ABC):
    """Read-only access to point-in-time customer feature snapshots."""

    @abstractmethod
    def available_snapshots(self) -> list[date]:
        """Return all snapshot dates present, ascending."""

    @abstractmethod
    def read_snapshot(self, snapshot: date) -> pd.DataFrame:
        """Return the full customer-feature table for one snapshot date."""


class SqlAnalyticsSource(DataSource):
    """Reads snapshots from the analytics database via SQLAlchemy.

    Expected table shape (``analytics.customer_features`` by default)::

        snapshot_date | CUSTOMER_NO | <feature columns...> | CHURN

    Each ETL run appends one row per customer for that snapshot, so the table
    is naturally partitioned by ``snapshot_date``. The label ``CHURN`` is the
    outcome observed for that snapshot's observation window.
    """

    def __init__(self, db: DatabaseConfig):
        self.db = db
        self._engine: "Engine | None" = None

    # -- connection -------------------------------------------------------
    @property
    def engine(self) -> "Engine":
        if self._engine is None:
            try:
                from sqlalchemy import create_engine
            except ImportError as exc:  # pragma: no cover
                raise DataExtractionError(
                    "SQLAlchemy is required for SqlAnalyticsSource. "
                    "Install with: pip install 'sqlalchemy>=2.0'"
                ) from exc
            log.info("Opening analytics DB connection")
            self._engine = create_engine(
                self.db.url, connect_args=self.db.connect_args, pool_pre_ping=True
            )
        return self._engine

    def _qualified_table(self) -> str:
        if self.db.source_schema:
            return f"{self.db.source_schema}.{self.db.source_table}"
        return self.db.source_table

    # -- interface --------------------------------------------------------
    def available_snapshots(self) -> list[date]:
        from sqlalchemy import text

        sql = text(
            f"SELECT DISTINCT {self.db.snapshot_column} AS snap "
            f"FROM {self._qualified_table()} "
            f"ORDER BY {self.db.snapshot_column} ASC"
        )
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(sql).fetchall()
        except Exception as exc:  # noqa: BLE001 - surfaced as our error type
            raise DataExtractionError(f"Failed to list snapshots: {exc}") from exc
        return [pd.to_datetime(r[0]).date() for r in rows]

    def read_snapshot(self, snapshot: date) -> pd.DataFrame:
        from sqlalchemy import text

        sql = text(
            f"SELECT * FROM {self._qualified_table()} "
            f"WHERE {self.db.snapshot_column} = :snap"
        )
        try:
            with self.engine.connect() as conn:
                df = pd.read_sql(sql, conn, params={"snap": snapshot})
        except Exception as exc:  # noqa: BLE001
            raise DataExtractionError(
                f"Failed to read snapshot {snapshot}: {exc}"
            ) from exc
        log.info("Read snapshot %s: %d rows", snapshot, len(df))
        return df


class InMemorySource(DataSource):
    """A ``DataSource`` backed by an in-memory frame -- for tests and local dev.

    The frame must carry a snapshot column (default ``snapshot_date``).
    """

    def __init__(self, frame: pd.DataFrame, snapshot_column: str = "snapshot_date"):
        if snapshot_column not in frame.columns:
            raise DataExtractionError(
                f"InMemorySource frame is missing '{snapshot_column}'"
            )
        self._frame = frame.copy()
        self._frame[snapshot_column] = pd.to_datetime(self._frame[snapshot_column])
        self.snapshot_column = snapshot_column

    def available_snapshots(self) -> list[date]:
        return sorted(self._frame[self.snapshot_column].dt.date.unique().tolist())

    def read_snapshot(self, snapshot: date) -> pd.DataFrame:
        mask = self._frame[self.snapshot_column].dt.date == snapshot
        return self._frame.loc[mask].reset_index(drop=True)
