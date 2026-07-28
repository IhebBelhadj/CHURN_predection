"""Evaluation metrics (banking-standard scoring).

Ported from the notebook's evaluation cell. These are the numbers the model
risk committee signs off on, and the same numbers the monitoring job will
recompute on fresh snapshots to detect drift. Everything returns plain Python
types so the metrics serialise straight into the run manifest (JSON).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_ks(y_true, y_prob) -> float:
    """Kolmogorov-Smirnov statistic -- max separation of the two CDFs."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def evaluate(y_true, y_prob, threshold: float) -> dict[str, float]:
    """Compute the standard metric panel at a given decision threshold."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_prob)
    return {
        "auc_roc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(compute_ks(y_true, y_prob), 4),
        "auc_pr": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "n": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
    }


def decile_lift(y_true, y_prob) -> pd.DataFrame:
    """Decile lift table -- a standard credit-scoring readout."""
    df = pd.DataFrame({"prob": np.asarray(y_prob), "actual": np.asarray(y_true)})
    df["decile"] = pd.qcut(
        df["prob"].rank(method="first"), q=10, labels=range(10, 0, -1)
    ).astype(int)
    baseline = df["actual"].mean()
    result = (
        df.groupby("decile")
        .agg(nb_clients=("actual", "count"),
             nb_churners=("actual", "sum"),
             avg_score=("prob", "mean"))
        .reset_index()
    )
    result["churn_rate"] = result["nb_churners"] / result["nb_clients"]
    result["lift"] = result["churn_rate"] / baseline
    result["pct_capture"] = result["nb_churners"] / df["actual"].sum()
    return result.sort_values("decile").reset_index(drop=True)
