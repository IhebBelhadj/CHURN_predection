"""End-to-end smoke test.

Runs the entire pipeline against an in-memory source with the scikit-learn
backend (so no DB or LightGBM is required), then loads the promoted model and
scores a snapshot. Verifies artifacts land in the registry, metrics are
sane, and lineage is recorded.
"""
from __future__ import annotations

from datetime import date

import pytest

from churn_pipeline import schema
from churn_pipeline.config import (
    CalibrationConfig,
    Config,
    ModelConfig,
    RegistryConfig,
    ScoringConfig,
    SplitConfig,
    ThresholdConfig,
)
from churn_pipeline.data.extract import resolve_snapshot_date
from churn_pipeline.data.sources import InMemorySource
from churn_pipeline.pipeline import run_training
from churn_pipeline.registry.registry import ModelRegistry
from churn_pipeline.scoring import score as score_mod


def _config(tmp_path) -> Config:
    return Config(
        split=SplitConfig(test_size=0.25, calibration_size=0.2, random_state=42),
        model=ModelConfig(backend="random_forest", params={"n_estimators": 80}),
        threshold=ThresholdConfig(strategy="cost", cost_fp=50, cost_fn=500),
        calibration=CalibrationConfig(enabled=True, method="isotonic"),
        registry=RegistryConfig(base_dir=str(tmp_path / "registry")),
        scoring=ScoringConfig(write_to_db=False, write_to_file=False),
    )


def test_snapshot_resolution(snapshot_frame):
    src = InMemorySource(snapshot_frame)
    # Latest
    assert resolve_snapshot_date(src, None) == date(2026, 6, 1)
    # Exact
    assert resolve_snapshot_date(src, date(2026, 5, 1)) == date(2026, 5, 1)
    # Falls back to nearest earlier snapshot
    assert resolve_snapshot_date(src, date(2026, 5, 20)) == date(2026, 5, 1)


def test_full_training_run(tmp_path, snapshot_frame):
    cfg = _config(tmp_path)
    src = InMemorySource(snapshot_frame)

    run = run_training(cfg, as_of=date(2026, 6, 1), source=src, score_after=True)

    # Run identity + lineage
    assert run.as_of == date(2026, 6, 1)
    assert run.manifest["data"]["as_of"] == "2026-06-01"

    # The model learned the planted signal.
    assert run.manifest["metrics"]["auc_roc"] > 0.7
    assert 0.0 < run.manifest["threshold"]["threshold"] < 1.0
    assert run.manifest["calibration"]["calibrated"] is True

    # Artifacts are registered and promoted.
    registry = ModelRegistry(cfg.registry)
    assert registry.latest_run_id() == run.run_id
    loaded = registry.load()
    assert loaded.all_features == schema.ALL_FEATURES

    # Scoring with the loaded model produces the expected columns.
    scored = score_mod.score_frame(loaded, snapshot_frame, date(2026, 6, 1))
    for col in ("CHURN_SCORE", "CHURN_PRED", "RISK_LEVEL", "MODEL_RUN_ID"):
        assert col in scored.columns
    assert scored["RISK_LEVEL"].isin(["CRITIQUE", "ELEVE", "MOYEN", "FAIBLE"]).all()


def test_no_promote_leaves_no_latest(tmp_path, single_snapshot):
    cfg = _config(tmp_path)
    src = InMemorySource(single_snapshot)
    run_training(cfg, as_of=None, source=src, score_after=False, promote=False)
    registry = ModelRegistry(cfg.registry)
    with pytest.raises(Exception):
        registry.latest_run_id()
