"""Threshold optimisation and KS/metric computation."""
import numpy as np

from churn_pipeline.config import ThresholdConfig
from churn_pipeline.models.evaluate import compute_ks, evaluate
from churn_pipeline.models.threshold import optimise_threshold


def _toy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    # Probabilities correlated with y so metrics are meaningful.
    p = np.clip(0.5 * y + rng.normal(0.25, 0.15, 2000), 0.01, 0.99)
    return y, p


def test_cost_strategy_prefers_recall_when_fn_expensive():
    y, p = _toy()
    cheap_fn = optimise_threshold(y, p, ThresholdConfig(strategy="cost", cost_fp=50, cost_fn=60))
    dear_fn = optimise_threshold(y, p, ThresholdConfig(strategy="cost", cost_fp=50, cost_fn=5000))
    # When missing a churner is very costly, the optimal threshold drops.
    assert dear_fn.threshold <= cheap_fn.threshold


def test_ks_between_zero_and_one():
    y, p = _toy()
    ks = compute_ks(y, p)
    assert 0.0 <= ks <= 1.0


def test_evaluate_keys_present():
    y, p = _toy()
    m = evaluate(y, p, 0.5)
    for key in ("auc_roc", "gini", "ks", "f1", "precision", "recall"):
        assert key in m
