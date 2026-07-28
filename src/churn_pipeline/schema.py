"""Canonical schema for the churn model.

Single source of truth for feature lists, the target, the customer identifier,
and the set of features that must never enter the model (data leakage).

These lists are ported verbatim from the experimentation notebook
(Etape 4 - Experimentation ML). Keeping them here -- rather than scattered
across the codebase -- means the training pipeline, the scoring job and the
validation gate all agree on exactly what the model consumes.
"""
from __future__ import annotations

# --- Identifier & target -------------------------------------------------
ID_COLUMN: str = "CUSTOMER_NO"
TARGET: str = "CHURN"

# --- Numeric features ----------------------------------------------------
FEATURES_NUM: list[str] = [
    "AGE",
    "ANCIENNETE_MOIS",
    "SALARY",
    "SCORE_KYC_NUM",
    "KYC_COMPLETE_FLAG",
    "NB_COMPTES_TOTAL",
    "NB_PRODUITS_LENDING",
    "NB_PRODUITS_DEPOSITS",
    "NB_PRODUITS_ACCOUNTS",
    "NB_PRODUITS_DISTINCTS",
    "TOTAL_CREDIT_AMOUNT",
    "SOLDE_TOTAL_DATA",
    "SOLDE_MOYEN_DATA",
    "SOLDE_ATB_MOYEN",
    "SOLDE_ATB_MIN",
    "NB_SOLDE_NEG",
    "NB_TX_6M",
    "NB_TX_PAR_MOIS",
    "MONTANT_TX_MOY",
    "MONTANT_ENTRANT",
    "MONTANT_SORTANT",
    "RATIO_ENT_SORT",
]

# --- Categorical features ------------------------------------------------
FEATURES_CAT: list[str] = [
    "NATURE_CLIENT",
    "MARITAL_STATUS",
    "PARTYCLASS",
    "NATIONALITY",
]

ALL_FEATURES: list[str] = FEATURES_NUM + FEATURES_CAT

# --- Leakage blocklist ---------------------------------------------------
# These columns either *define* the target or are mechanically derived from
# it. They must never appear in ALL_FEATURES. The validation gate raises if
# any of them sneaks into the feature set after an upstream ETL change.
LEAKY_FEATURES: list[str] = [
    "FLAG_INACTIF_6M",   # this IS the behavioural-churn label
    "FLAG_INACTIF_3M",   # partial leakage of the label
    "JOURS_INACTIVITE",  # raw component of behavioural churn
    "NB_COMPTES_ACTIFS",  # == 0 defines real churn
    "NB_COMPTES_FERMES",  # TOTAL - ACTIFS, perfectly correlated with churn
]

# --- Placeholder for unseen / missing categorical values -----------------
UNKNOWN_CATEGORY: str = "INCONNU"

# --- Risk tiers (probability -> business segment) ------------------------
# Ordered from most to least severe. The first matching lower-bound wins.
RISK_TIERS: list[tuple[str, float]] = [
    ("CRITIQUE", 0.70),
    ("ELEVE", 0.50),
    ("MOYEN", 0.30),
    ("FAIBLE", 0.0),
]


def risk_level(score: float) -> str:
    """Map a churn probability to a business risk tier."""
    for label, lower in RISK_TIERS:
        if score >= lower:
            return label
    return RISK_TIERS[-1][0]
