"""Decision-threshold optimisation.

The model outputs a probability; the business needs a yes/no "contact this
customer" decision. The notebook chose the threshold that minimises expected
business cost given the asymmetric payoff (missing a churner costs far more
than a wasted retention call). That cost strategy is the default; max-F1 is
also available.

The threshold is chosen on a held-out split (the test set), never on the data
the model trained on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from ..config import ThresholdConfig
from ..logging_setup import get_logger

log = get_logger("models.threshold")


@dataclass
class ThresholdResult:
    threshold: float
    strategy: str
    expected_cost: float
    f1: float


def optimise_threshold(y_true, y_prob, cfg: ThresholdConfig) -> ThresholdResult:
    """Search a probability grid for the best threshold under ``cfg.strategy``."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    grid = np.arange(cfg.grid_min, cfg.grid_max, cfg.grid_step)

    costs, f1s = [], []
    for thr in grid:
        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fp = cm[0, 1]
        fn = cm[1, 0]
        costs.append(fp * cfg.cost_fp + fn * cfg.cost_fn)
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    costs = np.asarray(costs)
    f1s = np.asarray(f1s)

    if cfg.strategy == "cost":
        idx = int(np.argmin(costs))
    elif cfg.strategy == "f1":
        idx = int(np.argmax(f1s))
    else:
        raise ValueError(f"Unknown threshold strategy: {cfg.strategy!r}")

    result = ThresholdResult(
        threshold=round(float(grid[idx]), 4),
        strategy=cfg.strategy,
        expected_cost=round(float(costs[idx]), 2),
        f1=round(float(f1s[idx]), 4),
    )
    log.info(
        "Threshold (%s) = %.2f | expected_cost=%.0f | f1=%.4f",
        result.strategy, result.threshold, result.expected_cost, result.f1,
    )
    return result
