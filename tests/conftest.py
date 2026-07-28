"""Shared test fixtures.

Builds a synthetic analytics snapshot with the exact schema the pipeline
expects and a learnable churn signal, so the full training cycle can run in CI
without a database or LightGBM. Two snapshot dates are emitted to exercise
point-in-time resolution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn_pipeline import schema


def _make_snapshot(n: int, snapshot_date: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # A latent risk drives both features and the label, creating real signal.
    risk = rng.normal(0, 1, n)

    data = {
        "AGE": rng.integers(18, 90, n),
        "ANCIENNETE_MOIS": rng.integers(1, 360, n),
        "SALARY": rng.gamma(2.0, 1500, n),
        "SCORE_KYC_NUM": rng.integers(0, 6, n),
        "KYC_COMPLETE_FLAG": rng.integers(0, 2, n),
        "NB_COMPTES_TOTAL": rng.integers(1, 6, n),
        "NB_PRODUITS_LENDING": rng.integers(0, 4, n),
        "NB_PRODUITS_DEPOSITS": rng.integers(0, 4, n),
        "NB_PRODUITS_ACCOUNTS": rng.integers(1, 5, n),
        "NB_PRODUITS_DISTINCTS": rng.integers(1, 8, n),
        "TOTAL_CREDIT_AMOUNT": rng.gamma(2.0, 5000, n),
        "SOLDE_TOTAL_DATA": rng.normal(10000, 5000, n) - risk * 3000,
        "SOLDE_MOYEN_DATA": rng.normal(8000, 4000, n) - risk * 2000,
        "SOLDE_ATB_MOYEN": rng.normal(5000, 3000, n),
        "SOLDE_ATB_MIN": rng.normal(1000, 2000, n),
        "NB_SOLDE_NEG": rng.integers(0, 12, n) + (risk > 1).astype(int) * 3,
        "NB_TX_6M": rng.poisson(30, n) - (risk * 5).astype(int),
        "NB_TX_PAR_MOIS": rng.poisson(5, n),
        "MONTANT_TX_MOY": rng.gamma(2.0, 200, n),
        "MONTANT_ENTRANT": rng.gamma(2.0, 3000, n),
        "MONTANT_SORTANT": rng.gamma(2.0, 3000, n),
        "RATIO_ENT_SORT": rng.uniform(0.2, 3.0, n),
        "NATURE_CLIENT": rng.choice(["PPH", "PM", "PRO", "CB"], n),
        "MARITAL_STATUS": rng.choice(["M", "C", "V", "D"], n),
        "PARTYCLASS": rng.choice(["Retail", "Corporate", "SME"], n),
        "NATIONALITY": rng.choice(["TN", "FR", "DZ"], n, p=[0.9, 0.07, 0.03]),
    }
    df = pd.DataFrame(data)

    # Label: logistic in the latent risk + a couple of features. ~20% churn.
    logit = -1.4 + 1.6 * risk + 0.00004 * (10000 - df["SOLDE_TOTAL_DATA"])
    prob = 1 / (1 + np.exp(-logit))
    df[schema.TARGET] = (rng.uniform(0, 1, n) < prob).astype(int)

    df[schema.ID_COLUMN] = [f"C{seed}{i:06d}" for i in range(n)]
    df["snapshot_date"] = pd.Timestamp(snapshot_date)
    return df


@pytest.fixture
def snapshot_frame() -> pd.DataFrame:
    """Two snapshots (May and June 2026) concatenated."""
    a = _make_snapshot(1500, "2026-05-01", seed=1)
    b = _make_snapshot(1500, "2026-06-01", seed=2)
    return pd.concat([a, b], ignore_index=True)


@pytest.fixture
def single_snapshot() -> pd.DataFrame:
    return _make_snapshot(1800, "2026-06-01", seed=7)
