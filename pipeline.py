"""Pipeline orchestration.

The single entry point that runs a full, timestamped training cycle and
returns a run manifest. Each stage is a thin call into a focused module, so
this file reads as the high-level recipe and stays easy to reason about.

Run shape::

    extract(as_of) -> validate -> preprocess.fit -> train
        -> evaluate(test) -> optimise_threshold(test) -> calibrate(holdout)
        -> register(promote) -> [optional] score full snapshot -> write back
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd

from . import schema
from .config import Config
from .data.extract import extract_snapshot
from .data.sources import DataSource, SqlAnalyticsSource
from .exceptions import TrainingError
from .features.preprocessing import ChurnPreprocessor
from .logging_setup import get_logger
from .models import calibrate as calibrate_mod
from .models import evaluate as evaluate_mod
from .models import threshold as threshold_mod
from .models import train as train_mod
from .registry.registry import ModelRegistry
from .scoring import score as score_mod
from .validation.checks import validate_snapshot

log = get_logger("pipeline")


@dataclass
class TrainingRun:
    run_id: str
    as_of: date
    manifest: dict[str, Any] = field(default_factory=dict)


def run_training(
    cfg: Config,
    as_of: date | None = None,
    source: DataSource | None = None,
    score_after: bool = True,
    promote: bool = True,
) -> TrainingRun:
    """Execute one full training run and return its manifest."""
    started = datetime.now(timezone.utc)
    source = source or SqlAnalyticsSource(cfg.database)

    # 1. Extract a point-in-time snapshot ------------------------------
    log.info("=== Stage 1/7: extract ===")
    snap = extract_snapshot(source, as_of)

    # 2. Validate (leakage gate + quality checklist) -------------------
    log.info("=== Stage 2/7: validate ===")
    report = validate_snapshot(snap.frame)

    # 3. Preprocess (fit on the snapshot's training split, see train) --
    log.info("=== Stage 3/7: preprocess ===")
    preprocessor = ChurnPreprocessor(
        features_num=list(schema.FEATURES_NUM),
        features_cat=list(schema.FEATURES_CAT),
    )
    X = preprocessor.fit_transform(snap.frame)
    y = snap.frame[schema.TARGET].astype(int)

    # 4. Train ----------------------------------------------------------
    log.info("=== Stage 4/7: train ===")
    fitted = train_mod.train(X, y, cfg.model, cfg.split)

    # 5. Threshold + evaluate on the test split ------------------------
    log.info("=== Stage 5/7: threshold + evaluate ===")
    test_prob = fitted.model.predict_proba(fitted.X_test)[:, 1]
    thr = threshold_mod.optimise_threshold(fitted.y_test, test_prob, cfg.threshold)
    metrics = evaluate_mod.evaluate(fitted.y_test, test_prob, thr.threshold)
    _assert_model_discriminates(test_prob, metrics)

    # 6. Calibrate on the dedicated hold-out ---------------------------
    log.info("=== Stage 6/7: calibrate ===")
    final_model, calib_metrics = calibrate_mod.calibrate(
        fitted.model, fitted.X_calib, fitted.y_calib, cfg.calibration
    )

    # 7. Register (immutable) and optionally promote -------------------
    log.info("=== Stage 7/7: register ===")
    registry = ModelRegistry(cfg.registry)
    run_id = registry.make_run_id(snap.as_of)
    manifest = _build_manifest(
        run_id=run_id, cfg=cfg, snap=snap, report=report, fitted=fitted,
        threshold=thr, metrics=metrics, calib_metrics=calib_metrics, started=started,
    )
    registry.save_run(run_id, final_model, preprocessor, manifest, promote=promote)

    # Optional: score the full snapshot with the freshly trained model -
    if score_after:
        log.info("Scoring full snapshot with the new model")
        loaded = registry.load(run_id)
        scores = score_mod.score_frame(loaded, snap.frame, snap.as_of)
        if cfg.scoring.write_to_db:
            score_mod.write_scores_to_db(scores, cfg.database)
        manifest["scoring"] = {
            "scored_rows": int(len(scores)),
            "predicted_churn_rate": round(float(scores["CHURN_PRED"].mean()), 4),
            "written_to_db": bool(cfg.scoring.write_to_db),
        }

    log.info("Run %s complete | AUC=%.4f KS=%.4f threshold=%.2f",
             run_id, metrics["auc_roc"], metrics["ks"], thr.threshold)
    return TrainingRun(run_id=run_id, as_of=snap.as_of, manifest=manifest)


MIN_VIABLE_AUC = 0.55
MIN_SCORE_STD = 1e-6


def _assert_model_discriminates(test_prob, metrics) -> None:
    """Refuse to promote a model whose scores carry no signal.

    A constant (or near-constant) probability over the test split means every
    customer lands in the same risk tier -- the symptom of a model that learned
    nothing. Better to fail the run loudly than silently ship it.
    """
    import numpy as np

    std = float(np.std(test_prob))
    auc = float(metrics.get("auc_roc", 0.0))
    tiers = {schema.risk_level(float(p)) for p in test_prob}

    if std < MIN_SCORE_STD:
        raise TrainingError(
            f"Degenerate model: test scores are constant (std={std:.2e}). "
            "Every customer would receive the same risk tier. Check that the "
            "training snapshot has signal and both churn classes are present."
        )
    if len(tiers) == 1:
        raise TrainingError(
            f"Degenerate model: all test customers fall in a single risk tier "
            f"({tiers.pop()}). The scores do not separate customers. Inspect the "
            "training snapshot before promoting."
        )
    if auc < MIN_VIABLE_AUC:
        raise TrainingError(
            f"Model does not discriminate: AUC={auc:.3f} < {MIN_VIABLE_AUC}. "
            "Refusing to promote. Inspect the training data for this snapshot."
        )


def _build_manifest(*, run_id, cfg, snap, report, fitted, threshold, metrics,
                    calib_metrics, started) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": started.isoformat(),
        "duration_seconds": round(
            (datetime.now(timezone.utc) - started).total_seconds(), 1
        ),
        "data": {
            "as_of": str(snap.as_of),
            "requested_as_of": str(snap.requested) if snap.requested else None,
            "rows": snap.n_rows,
            "churn_rate": round(float(snap.frame[schema.TARGET].mean()), 4),
        },
        "validation": report.as_dict(),
        "features": {
            "all_features": preprocessor_feature_list(),
            "n_numeric": len(schema.FEATURES_NUM),
            "n_categorical": len(schema.FEATURES_CAT),
        },
        "model": {
            "backend": cfg.model.backend,
            "scale_pos_weight": fitted.scale_pos_weight,
            "best_iteration": fitted.best_iteration,
        },
        "threshold": {
            "threshold": threshold.threshold,
            "strategy": threshold.strategy,
            "expected_cost": threshold.expected_cost,
            "cost_fp": cfg.threshold.cost_fp,
            "cost_fn": cfg.threshold.cost_fn,
        },
        "metrics": metrics,
        "calibration": calib_metrics,
    }


def preprocessor_feature_list() -> list[str]:
    return list(schema.ALL_FEATURES)
