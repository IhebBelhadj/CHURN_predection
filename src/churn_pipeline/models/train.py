"""Model training.

Orchestrates the splitting and fitting strategy:

    full snapshot
      |-- test            (held out for metrics + threshold selection)
      `-- train_full
            |-- calibration  (held out to calibrate probabilities)
            `-- train_core
                  |-- eval     (early-stopping watch set, LightGBM only)
                  `-- fit      (what the trees actually train on)

Every split is stratified on the label so the rare churn class stays
proportionally represented. Returning the splits (not just the model) lets the
pipeline compute test metrics, pick a threshold, and calibrate -- each on data
the model never saw.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import ModelConfig, SplitConfig
from ..exceptions import TrainingError
from ..logging_setup import get_logger
from . import factory

log = get_logger("models.train")


@dataclass
class TrainingArtifacts:
    model: object
    X_test: pd.DataFrame
    y_test: pd.Series
    X_calib: pd.DataFrame
    y_calib: pd.Series
    scale_pos_weight: float
    best_iteration: int | None


def train(X: pd.DataFrame, y: pd.Series, model_cfg: ModelConfig,
          split_cfg: SplitConfig) -> TrainingArtifacts:
    rs = split_cfg.random_state

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=split_cfg.test_size, stratify=y, random_state=rs
    )
    X_core, X_calib, y_core, y_calib = train_test_split(
        X_train_full, y_train_full,
        test_size=split_cfg.calibration_size, stratify=y_train_full, random_state=rs,
    )

    n_pos = int((y_core == 1).sum())
    n_neg = int((y_core == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise TrainingError("Training core split has a single class -- cannot train")
    spw = round(n_neg / n_pos, 4)

    estimator = factory.build_estimator(model_cfg.backend, model_cfg.params, rs)
    best_iteration: int | None = None

    if factory.supports_early_stopping(model_cfg.backend):
        import lightgbm as lgb

        X_fit, X_eval, y_fit, y_eval = train_test_split(
            X_core, y_core, test_size=model_cfg.eval_size,
            stratify=y_core, random_state=rs,
        )
        log.info("Fitting %s with early stopping (rounds=%d)",
                 model_cfg.backend, model_cfg.early_stopping_rounds)
        estimator.fit(
            X_fit, y_fit,
            eval_set=[(X_eval, y_eval)],
            callbacks=[
                lgb.early_stopping(model_cfg.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        best_iteration = getattr(estimator, "best_iteration_", None)
        log.info("Trained; best_iteration=%s", best_iteration)
    else:
        log.info("Fitting %s on %d rows", model_cfg.backend, len(X_core))
        estimator.fit(X_core, y_core)

    return TrainingArtifacts(
        model=estimator,
        X_test=X_test, y_test=y_test,
        X_calib=X_calib, y_calib=y_calib,
        scale_pos_weight=spw,
        best_iteration=best_iteration,
    )
