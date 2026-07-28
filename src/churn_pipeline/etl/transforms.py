"""Feature engineering: raw sources -> analytics.customer_features row.

Each _build_* function takes one source DataFrame and returns a per-customer
aggregation. build_snapshot joins them all and returns the final frame ready
to be written to the DB.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# KYC score ordinal map (Low Risk -> High Risk)
# ---------------------------------------------------------------------------
_SCORE_KYC_MAP: dict[str, int] = {
    "LR":  1,   # Low Risk
    "MR":  2,   # Medium Risk
    "HR":  3,   # High Risk
    "VHR": 4,   # Very High Risk
    "PEP": 5,   # Politically Exposed Person
}


# ---------------------------------------------------------------------------
# Per-source aggregations
# ---------------------------------------------------------------------------

def _build_customer_static(data: pd.DataFrame, snapshot: date) -> pd.DataFrame:
    """One row per customer: demographics + KYC fields.

    Takes the first non-null value per customer because these attributes are
    repeated across account rows for the same person.
    """
    snap_ts = pd.Timestamp(snapshot)

    def first(series: pd.Series):
        return series.dropna().iloc[0] if series.notna().any() else pd.NA

    agg = (
        data.groupby("CUSTOMER_NO")
        .agg(
            _dob=("DATE_OF_BIRTH", first),
            _open=("CUST_OPENING_DATE", first),
            SALARY=("SALARY", "max"),
            _score_kyc=("SCORE_KYC", first),
            _completed=("COMPLETED_FILE", first),
            NATURE_CLIENT=("NATURE_CLIENT", first),
            MARITAL_STATUS=("MARITAL_STATUS", first),
            PARTYCLASS=("PARTYCLASS", first),
            NATIONALITY=("NATIONALITY", first),
        )
        .reset_index()
    )

    agg["_dob"] = pd.to_datetime(agg["_dob"], errors="coerce")
    agg["_open"] = pd.to_datetime(agg["_open"], errors="coerce")

    agg["AGE"] = ((snap_ts - agg["_dob"]).dt.days / 365.25).round(1)
    agg["ANCIENNETE_MOIS"] = (
        (snap_ts.year - agg["_open"].dt.year) * 12
        + (snap_ts.month - agg["_open"].dt.month)
    ).clip(lower=0)
    agg["SCORE_KYC_NUM"] = (
        agg["_score_kyc"].map(_SCORE_KYC_MAP).fillna(0).astype(int)
    )
    agg["KYC_COMPLETE_FLAG"] = (
        agg["_completed"].str.upper().eq("YES").astype(int)
    )

    return agg.drop(columns=["_dob", "_open", "_score_kyc", "_completed"])


def _build_account_aggregates(data: pd.DataFrame) -> pd.DataFrame:
    """Product counts, balance totals — all from the master account file."""
    active_statuses = {"Active", "CURRENT", "UNAUTH"}

    df = data.copy()
    df["_is_active"] = df["ACCOUNT_STATUS"].isin(active_statuses).astype(int)
    df["_is_closed"] = df["ACCOUNT_STATUS"].eq("Closed").astype(int)
    df["_is_lending"] = df["PRODUCT_LINE"].eq("LENDING").astype(int)
    df["_is_deposits"] = df["PRODUCT_LINE"].eq("DEPOSITS").astype(int)
    df["_is_accounts"] = df["PRODUCT_LINE"].eq("ACCOUNTS").astype(int)
    df["_credit_amt"] = df["AMOUNT"].where(df["_is_lending"].astype(bool), 0).fillna(0)

    agg = (
        df.groupby("CUSTOMER_NO")
        .agg(
            NB_COMPTES_TOTAL=("ACCOUNT_NO", "nunique"),
            NB_COMPTES_ACTIFS=("_is_active", "sum"),
            NB_COMPTES_FERMES=("_is_closed", "sum"),
            NB_PRODUITS_LENDING=("_is_lending", "sum"),
            NB_PRODUITS_DEPOSITS=("_is_deposits", "sum"),
            NB_PRODUITS_ACCOUNTS=("_is_accounts", "sum"),
            NB_PRODUITS_DISTINCTS=("PRODUCT_LINE", lambda s: s.dropna().nunique()),
            TOTAL_CREDIT_AMOUNT=("_credit_amt", "sum"),
            SOLDE_TOTAL_DATA=("ACCT_BALANCE", "sum"),
            SOLDE_MOYEN_DATA=("ACCT_BALANCE", "mean"),
        )
        .reset_index()
    )
    return agg


def _build_balance_aggregates(accounts: pd.DataFrame) -> pd.DataFrame:
    """SOLDE_ATB_* and NB_SOLDE_NEG from the ATB accounts balance file."""
    df = accounts.copy()
    df["_neg"] = (df["BALANCE"] < 0).astype(int)

    agg = (
        df.groupby("CUSTOMER_NO")
        .agg(
            SOLDE_ATB_MOYEN=("BALANCE", "mean"),
            SOLDE_ATB_MIN=("BALANCE", "min"),
            NB_SOLDE_NEG=("_neg", "sum"),
        )
        .reset_index()
    )
    return agg


def _build_transaction_aggregates(tx: pd.DataFrame, snapshot: date) -> pd.DataFrame:
    """Transaction activity and churn label from the journal des mouvements."""
    snap_ts = pd.Timestamp(snapshot)
    window_start = snap_ts - pd.DateOffset(months=6)

    tx_all = tx.dropna(subset=["AMOUNT_LCY", "BOOKING_DATE"]).copy()

    # Last transaction date per customer (all history — for inactivity)
    last_tx = (
        tx_all.groupby("CUSTOMER_NO")["BOOKING_DATE"]
        .max()
        .reset_index()
        .rename(columns={"BOOKING_DATE": "_last_tx_date"})
    )

    # 6-month window for volume / amount features
    tx_6m = tx_all[tx_all["BOOKING_DATE"] >= window_start].copy()
    tx_6m["_in"] = tx_6m["AMOUNT_LCY"].clip(lower=0)
    tx_6m["_out"] = tx_6m["AMOUNT_LCY"].clip(upper=0).abs()

    agg_6m = (
        tx_6m.groupby("CUSTOMER_NO")
        .agg(
            NB_TX_6M=("AMOUNT_LCY", "count"),
            MONTANT_TX_MOY=("AMOUNT_LCY", lambda s: s.abs().mean()),
            MONTANT_ENTRANT=("_in", "sum"),
            MONTANT_SORTANT=("_out", "sum"),
        )
        .reset_index()
    )
    agg_6m["NB_TX_PAR_MOIS"] = (agg_6m["NB_TX_6M"] / 6).round(2)
    agg_6m["RATIO_ENT_SORT"] = (
        agg_6m["MONTANT_ENTRANT"] / (agg_6m["MONTANT_SORTANT"] + 1e-9)
    ).round(4)

    agg = last_tx.merge(agg_6m, on="CUSTOMER_NO", how="outer")

    agg["JOURS_INACTIVITE"] = (snap_ts - agg["_last_tx_date"]).dt.days
    agg["FLAG_INACTIF_3M"] = (agg["JOURS_INACTIVITE"] > 90).astype(int)
    agg["FLAG_INACTIF_6M"] = (agg["JOURS_INACTIVITE"] > 180).astype(int)
    agg["CHURN"] = agg["FLAG_INACTIF_6M"]

    # Customers with no transactions in the 6M window get zeros
    for col in ["NB_TX_6M", "NB_TX_PAR_MOIS", "MONTANT_TX_MOY",
                "MONTANT_ENTRANT", "MONTANT_SORTANT", "RATIO_ENT_SORT"]:
        agg[col] = agg[col].fillna(0)

    return agg.drop(columns=["_last_tx_date"])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_snapshot(
    data: pd.DataFrame,
    accounts: pd.DataFrame | None,
    transactions: pd.DataFrame | None,
    snapshot: date,
) -> pd.DataFrame:
    """Join all feature groups into one frame ready for analytics.customer_features."""
    static = _build_customer_static(data, snapshot)
    acct = _build_account_aggregates(data)
    frame = static.merge(acct, on="CUSTOMER_NO", how="left")

    if accounts is not None and not accounts.empty:
        bal = _build_balance_aggregates(accounts)
        frame = frame.merge(bal, on="CUSTOMER_NO", how="left")
    else:
        frame[["SOLDE_ATB_MOYEN", "SOLDE_ATB_MIN", "NB_SOLDE_NEG"]] = 0.0

    _tx_zero_cols = ["NB_TX_6M", "NB_TX_PAR_MOIS", "MONTANT_TX_MOY",
                     "MONTANT_ENTRANT", "MONTANT_SORTANT", "RATIO_ENT_SORT",
                     "JOURS_INACTIVITE", "FLAG_INACTIF_3M", "FLAG_INACTIF_6M", "CHURN"]

    if transactions is not None and not transactions.empty:
        tx_agg = _build_transaction_aggregates(transactions, snapshot)
        frame = frame.merge(tx_agg, on="CUSTOMER_NO", how="left")
    else:
        for col in _tx_zero_cols:
            frame[col] = 0

    # Customers absent from transaction data get zero-activity defaults
    for col in _tx_zero_cols:
        frame[col] = frame[col].fillna(0)

    # Fill remaining NaNs from outer joins
    frame[["SOLDE_ATB_MOYEN", "SOLDE_ATB_MIN"]] = (
        frame[["SOLDE_ATB_MOYEN", "SOLDE_ATB_MIN"]].fillna(0.0)
    )
    frame["NB_SOLDE_NEG"] = frame["NB_SOLDE_NEG"].fillna(0).astype(int)
    frame["CHURN"] = frame["CHURN"].astype(int)

    frame["snapshot_date"] = pd.Timestamp(snapshot)
    return frame
