"""Snapshot resolution.

The pipeline trains on a single point-in-time snapshot. This module turns a
loose ``--as-of`` request into a concrete, reproducible snapshot date and
pulls the corresponding frame. Resolving "as of date X" to "the latest
snapshot on or before X" makes scheduled runs robust to the ETL landing a day
late, while keeping every run pinned to a real, auditable snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from ..exceptions import DataExtractionError
from ..logging_setup import get_logger
from .sources import DataSource

log = get_logger("data.extract")


@dataclass
class Snapshot:
    """An extracted, point-in-time training snapshot."""

    as_of: date            # the resolved snapshot date actually used
    requested: date | None  # what the caller asked for (None = latest)
    frame: pd.DataFrame

    @property
    def n_rows(self) -> int:
        return len(self.frame)


def resolve_snapshot_date(source: DataSource, requested: date | None) -> date:
    """Resolve a requested date to a concrete available snapshot.

    - ``requested is None`` -> the most recent snapshot available.
    - otherwise -> the latest snapshot on or before ``requested``.
    """
    available = source.available_snapshots()
    if not available:
        raise DataExtractionError("No snapshots available in the analytics source")

    if requested is None:
        resolved = available[-1]
        log.info("No as-of given; using latest snapshot %s", resolved)
        return resolved

    eligible = [d for d in available if d <= requested]
    if not eligible:
        raise DataExtractionError(
            f"No snapshot on or before {requested}; "
            f"earliest available is {available[0]}"
        )
    resolved = eligible[-1]
    if resolved != requested:
        log.info("Requested %s; nearest available snapshot is %s", requested, resolved)
    return resolved


def extract_snapshot(source: DataSource, requested: date | None) -> Snapshot:
    """Resolve and read a snapshot in one step."""
    as_of = resolve_snapshot_date(source, requested)
    frame = source.read_snapshot(as_of)
    if frame.empty:
        raise DataExtractionError(f"Snapshot {as_of} resolved but returned 0 rows")
    return Snapshot(as_of=as_of, requested=requested, frame=frame)
