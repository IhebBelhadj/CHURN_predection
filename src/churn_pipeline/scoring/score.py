"""Batch scoring.

Applies a registered (calibrated) model to a customer snapshot and produces
the scored table the business consumes::

    CUSTOMER_NO | CHURN_SCORE | CHURN_PRED | RISK_LEVEL | SNAPSHOT_DATE | MODEL_RUN_ID

The same preprocessor that was fit during training is reused, so scoring and
training treat features identically. The lineage columns (snapshot + model run
id) make every score traceable back to the exact model and data that produced
it.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .. import schema
from ..logging_setup import get_logger
from ..registry.registry import LoadedModel

log = get_logger("scoring")


def score_frame(loaded: LoadedModel, raw: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Score a raw snapshot frame with a loaded model. Returns the scored table."""
    X = loaded.preprocessor.transform(raw)
    proba = loaded.model.predict_proba(X)[:, 1]
    threshold = loaded.threshold

    out = pd.DataFrame({
        schema.ID_COLUMN: raw[schema.ID_COLUMN].to_numpy(),
        "CHURN_SCORE": np.round(proba, 4),
        "CHURN_PRED": (proba >= threshold).astype(int),
        "RISK_LEVEL": [schema.risk_level(p) for p in proba],
        "SNAPSHOT_DATE": pd.Timestamp(as_of),
        "MODEL_RUN_ID": loaded.run_id,
    })

    dist = out["RISK_LEVEL"].value_counts().to_dict()
    log.info("Scored %d customers | risk tiers: %s", len(out), dist)
    return out


def write_scores_to_db(scores: pd.DataFrame, db, if_exists: str = "append") -> None:
    """Persist scores to the analytics output table (idempotent per snapshot).

    Replaces any existing rows for the same snapshot first, so re-running a
    day's scoring does not duplicate it.
    """
    from sqlalchemy import create_engine, text

    engine = create_engine(db.url, connect_args=db.connect_args, pool_pre_ping=True)
    table = db.output_table
    schema_name = db.output_schema or None
    snap = scores["SNAPSHOT_DATE"].iloc[0]

    with engine.begin() as conn:
        qualified = f"{schema_name}.{table}" if schema_name else table
        try:
            conn.execute(
                text(f"DELETE FROM {qualified} WHERE SNAPSHOT_DATE = :snap"),
                {"snap": snap},
            )
        except Exception:  # noqa: BLE001 - table may not exist yet on first run
            pass
        scores.to_sql(table, conn, schema=schema_name, if_exists=if_exists, index=False)
    log.info("Wrote %d scores to %s", len(scores), table)
