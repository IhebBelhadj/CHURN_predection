"""Preprocessing.

A single, persistable object that turns a raw snapshot into the numeric
matrix the model consumes. It is fit on the training split only and then
reused -- unchanged -- for evaluation, calibration and every future scoring
run. Fitting on train only avoids leaking test-set statistics into the
imputation medians and category vocabularies.

Two production hardening points over the notebook:

* **Unseen categories.** At ``transform`` time any category not seen during
  ``fit`` (a new nationality, a renamed segment) is mapped to ``INCONNU``
  rather than raising or silently producing a novel integer code.
* **Frozen column order.** ``transform`` always returns columns in
  ``ALL_FEATURES`` order, so the model never receives features in a shuffled
  layout because the warehouse changed its ``SELECT *`` ordering.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import schema
from ..exceptions import TrainingError
from ..logging_setup import get_logger

log = get_logger("features.preprocessing")


@dataclass
class ChurnPreprocessor:
    """Encode categoricals and impute numerics, reproducibly.

    Stateless until :meth:`fit` is called. After fitting it carries the
    category vocabularies and numeric medians required to transform any future
    frame the same way -- which is exactly what we persist to the registry.
    """

    features_num: list[str] = field(default_factory=lambda: list(schema.FEATURES_NUM))
    features_cat: list[str] = field(default_factory=lambda: list(schema.FEATURES_CAT))

    # learned state
    cat_vocab_: dict[str, dict[str, int]] = field(default_factory=dict)
    num_median_: dict[str, float] = field(default_factory=dict)
    fitted_: bool = False

    @property
    def all_features(self) -> list[str]:
        return list(self.features_num) + list(self.features_cat)

    # -- fit --------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "ChurnPreprocessor":
        self._check_columns(df)

        # Categorical vocabularies. INCONNU is always code 0 so that unseen
        # values at transform time have a stable, reserved slot.
        self.cat_vocab_ = {}
        for col in self.features_cat:
            values = df[col].fillna(schema.UNKNOWN_CATEGORY).astype(str)
            uniques = sorted(set(values) | {schema.UNKNOWN_CATEGORY})
            uniques.remove(schema.UNKNOWN_CATEGORY)
            vocab = {schema.UNKNOWN_CATEGORY: 0}
            vocab.update({val: i + 1 for i, val in enumerate(uniques)})
            self.cat_vocab_[col] = vocab

        # Numeric medians for imputation.
        self.num_median_ = {}
        for col in self.features_num:
            s = pd.to_numeric(df[col], errors="coerce")
            median = float(s.median())
            self.num_median_[col] = 0.0 if np.isnan(median) else median

        self.fitted_ = True
        log.info(
            "Preprocessor fitted: %d numeric, %d categorical features",
            len(self.features_num), len(self.features_cat),
        )
        return self

    # -- transform --------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise TrainingError("ChurnPreprocessor.transform called before fit")
        self._check_columns(df)

        out = pd.DataFrame(index=df.index)

        for col in self.features_num:
            s = pd.to_numeric(df[col], errors="coerce")
            out[col] = s.fillna(self.num_median_[col])

        for col in self.features_cat:
            vocab = self.cat_vocab_[col]
            unknown_code = vocab[schema.UNKNOWN_CATEGORY]
            values = df[col].fillna(schema.UNKNOWN_CATEGORY).astype(str)
            out[col] = values.map(vocab).fillna(unknown_code).astype(int)

        # Freeze column order.
        out = out[self.all_features]

        if out.isnull().to_numpy().sum() != 0:
            raise TrainingError("NaNs remain after preprocessing -- investigate input")
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # -- helpers ----------------------------------------------------------
    def _check_columns(self, df: pd.DataFrame) -> None:
        missing = sorted(set(self.all_features) - set(df.columns))
        if missing:
            raise TrainingError(f"Input frame missing feature columns: {missing}")
