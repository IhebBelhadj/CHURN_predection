"""Probability calibration.

Tree ensembles produce well-ranked but poorly *calibrated* scores: a 0.8 does
not necessarily mean an 80% churn chance. For a score that the business reads
as a probability (and for stable risk-tier cutoffs), we calibrate.

Calibration runs on a dedicated hold-out the model never trained on. The base
model is frozen so it is never refit. We guard small hold-outs explicitly:
``CalibratedClassifierCV`` runs an internal cross-validation, which fails or
degenerates when the fold (or its minority class) is tiny, so below a safe
size we skip calibration and return the raw model rather than ship a model
whose scores have collapsed to a single value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

from ..config import CalibrationConfig
from ..logging_setup import get_logger

log = get_logger("models.calibrate")

# Need at least this many calibration rows, and this many of the minority
# class, before an internal CV calibration is trustworthy.
MIN_CALIB_ROWS = 50
MIN_CLASS_COUNT = 10
MAX_CV_SPLITS = 5


def _frozen(model):
    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6
        return FrozenEstimator(model), True
    except ImportError:  # pragma: no cover - older sklearn
        return model, False


def _safe_splits(y) -> int:
    counts = np.bincount(np.asarray(y).astype(int))
    minority = int(counts.min()) if counts.size else 0
    return max(2, min(MAX_CV_SPLITS, minority))


def calibrate(model, X_calib: pd.DataFrame, y_calib, cfg: CalibrationConfig):
    """Return a calibrated wrapper around ``model`` plus before/after Brier scores.

    Falls back to the raw model (calibrated=False) when calibration is disabled
    or the hold-out is too small to calibrate safely.
    """
    y_calib = np.asarray(y_calib).astype(int)
    raw_prob = model.predict_proba(X_calib)[:, 1]
    brier_raw = float(brier_score_loss(y_calib, raw_prob))

    counts = np.bincount(y_calib, minlength=2)
    too_small = (
        len(y_calib) < MIN_CALIB_ROWS
        or counts.min() < MIN_CLASS_COUNT
    )

    if not cfg.enabled or too_small:
        reason = "disabled" if not cfg.enabled else (
            f"hold-out too small (rows={len(y_calib)}, "
            f"min_class={int(counts.min())})"
        )
        log.warning("Skipping calibration: %s; using raw probabilities (Brier=%.4f)",
                    reason, brier_raw)
        return model, {"method": None, "brier_raw": round(brier_raw, 4),
                       "brier_calibrated": None, "calibrated": False,
                       "skipped_reason": reason if too_small and cfg.enabled else None}

    base, _ = _frozen(model)
    calibrated = CalibratedClassifierCV(base, method=cfg.method, cv=_safe_splits(y_calib))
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
