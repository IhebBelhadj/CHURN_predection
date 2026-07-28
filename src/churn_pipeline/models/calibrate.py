"""Probability calibration.

Tree ensembles produce well-ranked but poorly *calibrated* scores: a 0.8 does
not necessarily mean an 80% churn chance. For a score that the business reads
as a probability (and for stable risk-tier cutoffs), we calibrate.

The notebook noted -- correctly -- that calibrating on the test set is only
illustrative. Here we calibrate on a dedicated hold-out split that the model
never trained on, using ``cv="prefit"`` so the base model is frozen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

from ..config import CalibrationConfig
from ..logging_setup import get_logger

log = get_logger("models.calibrate")


def _wrap_prefit(model, method: str) -> CalibratedClassifierCV:
    """Calibrate an already-fitted model, across scikit-learn versions.

    scikit-learn >= 1.6 removed ``cv="prefit"`` in favour of wrapping the
    fitted estimator in ``FrozenEstimator``. We prefer that path and fall back
    to ``cv="prefit"`` on older versions.
    """
    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6
        return CalibratedClassifierCV(FrozenEstimator(model), method=method)
    except ImportError:  # pragma: no cover - older sklearn
        return CalibratedClassifierCV(model, cv="prefit", method=method)


def calibrate(model, X_calib: pd.DataFrame, y_calib, cfg: CalibrationConfig):
    """Return a calibrated wrapper around ``model`` plus before/after Brier scores.

    If calibration is disabled, returns ``(model, metrics)`` unchanged so the
    caller can treat the result uniformly.
    """
    raw_prob = model.predict_proba(X_calib)[:, 1]
    brier_raw = float(brier_score_loss(y_calib, raw_prob))

    if not cfg.enabled:
        log.info("Calibration disabled; using raw probabilities (Brier=%.4f)", brier_raw)
        return model, {"brier_raw": round(brier_raw, 4), "brier_calibrated": None,
                       "calibrated": False}

    calibrated = _wrap_prefit(model, cfg.method)
    calibrated.fit(X_calib, y_calib)
    cal_prob = calibrated.predict_proba(X_calib)[:, 1]
    brier_cal = float(brier_score_loss(y_calib, cal_prob))

    log.info("Calibration (%s): Brier %.4f -> %.4f", cfg.method, brier_raw, brier_cal)
    return calibrated, {
        "method": cfg.method,
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_cal, 4),
        "calibrated": True,
    }
