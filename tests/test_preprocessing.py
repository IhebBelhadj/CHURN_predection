"""Preprocessor behaviour, especially unseen-category and NaN handling."""
import numpy as np
import pandas as pd
import pytest

from churn_pipeline import schema
from churn_pipeline.exceptions import TrainingError
from churn_pipeline.features.preprocessing import ChurnPreprocessor


def test_fit_transform_produces_numeric_matrix(single_snapshot):
    pre = ChurnPreprocessor()
    X = pre.fit_transform(single_snapshot)
    assert list(X.columns) == schema.ALL_FEATURES
    assert X.isnull().to_numpy().sum() == 0
    assert all(np.issubdtype(dt, np.number) for dt in X.dtypes)


def test_unseen_category_maps_to_unknown(single_snapshot):
    pre = ChurnPreprocessor().fit(single_snapshot)
    new = single_snapshot.head(5).copy()
    new["NATIONALITY"] = "ZZ"  # never seen during fit
    X = pre.transform(new)
    unknown_code = pre.cat_vocab_["NATIONALITY"][schema.UNKNOWN_CATEGORY]
    assert (X["NATIONALITY"] == unknown_code).all()


def test_nan_categorical_becomes_unknown(single_snapshot):
    pre = ChurnPreprocessor().fit(single_snapshot)
    new = single_snapshot.head(5).copy()
    new.loc[new.index, "MARITAL_STATUS"] = np.nan
    X = pre.transform(new)
    assert X["MARITAL_STATUS"].notna().all()


def test_numeric_nan_imputed_with_train_median(single_snapshot):
    pre = ChurnPreprocessor().fit(single_snapshot)
    new = single_snapshot.head(10).copy()
    new["SALARY"] = np.nan
    X = pre.transform(new)
    assert np.allclose(X["SALARY"], pre.num_median_["SALARY"])


def test_transform_before_fit_raises(single_snapshot):
    with pytest.raises(TrainingError):
        ChurnPreprocessor().transform(single_snapshot)


def test_column_order_is_frozen(single_snapshot):
    pre = ChurnPreprocessor().fit(single_snapshot)
    shuffled = single_snapshot[single_snapshot.columns[::-1]]
    X = pre.transform(shuffled)
    assert list(X.columns) == schema.ALL_FEATURES
