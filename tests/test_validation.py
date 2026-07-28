"""Validation gate: leakage is fatal, quality issues are surfaced."""
import pandas as pd
import pytest

from churn_pipeline import schema
from churn_pipeline.exceptions import DataValidationError, LeakageError
from churn_pipeline.validation.checks import (
    assert_no_leakage,
    validate_snapshot,
)


def test_clean_snapshot_passes(single_snapshot):
    report = validate_snapshot(single_snapshot)
    assert report.ok


def test_leaky_feature_aborts(single_snapshot):
    bad = single_snapshot.copy()
    bad["NB_COMPTES_FERMES"] = 0
    with pytest.raises(LeakageError):
        validate_snapshot(bad)


def test_missing_required_column_aborts(single_snapshot):
    bad = single_snapshot.drop(columns=["AGE"])
    with pytest.raises(DataValidationError):
        validate_snapshot(bad)


def test_assert_no_leakage_lists_offenders():
    cols = schema.ALL_FEATURES + ["JOURS_INACTIVITE"]
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(cols)
    assert "JOURS_INACTIVITE" in str(exc.value)
