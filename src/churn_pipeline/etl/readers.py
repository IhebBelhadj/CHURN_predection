"""Raw CSV readers for each data source.

Each reader returns a clean DataFrame with consistent dtypes and NaN in place
of the literal string 'NULL' that appears in some source files.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

_NULL_VALUES = {"NULL", "null", "N/A", "n/a", "", "None"}

# Columns whose values are YYYYMMDD integers/strings representing dates.
_DATA_DATE_COLS = ["CUST_OPENING_DATE", "DATE_OF_BIRTH", "ACCT_OPENING_DATE",
                   "ACCT_CLOSE_DATE", "STARTDATE", "MATURITYDATE", "LAST_REVIEW_DATE",
                   "NEXT__REVIEW_DATE"]
_TX_DATE_COLS = ["BOOKING_DATE"]


def _parse_yyyymmdd(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str).str.strip(), format="%Y%m%d", errors="coerce")


def read_data(path: str | Path) -> pd.DataFrame:
    """Customer + account master file (semicolon-separated)."""
    df = pd.read_csv(
        path,
        sep=";",
        dtype=str,
        na_values=_NULL_VALUES,
        keep_default_na=False,
    )
    for col in _DATA_DATE_COLS:
        if col in df.columns:
            df[col] = _parse_yyyymmdd(df[col])
    for col in ["ACCT_BALANCE", "AMOUNT", "SALARY", "FIXEDRATE"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_accounts(path: str | Path) -> pd.DataFrame:
    """ATB account balance snapshot (comma-separated)."""
    df = pd.read_csv(
        path,
        dtype=str,
        na_values=_NULL_VALUES,
        keep_default_na=False,
    )
    if "OPENING_DATE" in df.columns:
        df["OPENING_DATE"] = _parse_yyyymmdd(df["OPENING_DATE"])
    df["BALANCE"] = pd.to_numeric(df["BALANCE"], errors="coerce")
    df["CUSTOMER_NO"] = df["CUSTOMER_NO"].str.strip()
    return df


def read_transactions(path: str | Path) -> pd.DataFrame:
    """Journal des mouvements / transaction file (comma-separated)."""
    df = pd.read_csv(
        path,
        dtype=str,
        na_values=_NULL_VALUES,
        keep_default_na=False,
    )
    for col in _TX_DATE_COLS:
        if col in df.columns:
            df[col] = _parse_yyyymmdd(df[col])
    df["AMOUNT_LCY"] = pd.to_numeric(df["AMOUNT_LCY"], errors="coerce")
    # Normalise customer key name to CUSTOMER_NO for consistency
    if "CUSTOMER_ID" in df.columns and "CUSTOMER_NO" not in df.columns:
        df = df.rename(columns={"CUSTOMER_ID": "CUSTOMER_NO"})
    df["CUSTOMER_NO"] = df["CUSTOMER_NO"].astype(str).str.strip()
    return df
