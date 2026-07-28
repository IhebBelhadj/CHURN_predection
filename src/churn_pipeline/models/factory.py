"""Model factory.

Maps a backend name + parameter dict to a fitted-capable estimator. The
production backend is ``lightgbm`` with the hyperparameters carried over from
the experimentation notebook's tuned model. ``random_forest`` is a
scikit-learn fallback with no extra dependencies, used in CI and for local
smoke runs.

Centralising construction here means the rest of the pipeline treats the
model as an opaque ``predict_proba`` provider, and adding CatBoost / XGBoost
later is purely additive.
"""
from __future__ import annotations

from typing import Any

from ..exceptions import TrainingError
from ..logging_setup import get_logger

log = get_logger("models.factory")

# Defaults mirror the notebook. Anything in ModelConfig.params overrides them.
_LIGHTGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 2000,
    "max_depth": 7,
    "num_leaves": 63,
    "learning_rate": 0.02,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 50,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "is_unbalance": True,
    "n_jobs": -1,
    "verbose": -1,
}

_RANDOM_FOREST_DEFAULTS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 12,
    "min_samples_leaf": 50,
    "min_samples_split": 100,
    "class_weight": "balanced",
    "max_features": "sqrt",
    "n_jobs": -1,
}


def supports_early_stopping(backend: str) -> bool:
    return backend == "lightgbm"


def build_estimator(backend: str, params: dict[str, Any], random_state: int):
    """Construct an unfitted estimator for the requested backend."""
    overrides = dict(params or {})

    if backend == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover
            raise TrainingError(
                "lightgbm is not installed. Either `pip install lightgbm` or "
                "set model.backend: random_forest in the config."
            ) from exc
        merged = {**_LIGHTGBM_DEFAULTS, "random_state": random_state, **overrides}
        log.info("Building LightGBM estimator")
        return LGBMClassifier(**merged)

    if backend == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        merged = {**_RANDOM_FOREST_DEFAULTS, "random_state": random_state, **overrides}
        log.info("Building RandomForest estimator (scikit-learn fallback)")
        return RandomForestClassifier(**merged)

    raise TrainingError(f"Unknown model backend: {backend!r}")
