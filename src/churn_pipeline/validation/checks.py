"""Data validation.

Two responsibilities:

1. **Leakage gate (hard).** If any blocklisted column has reappeared in the
   feature set -- e.g. an upstream ETL change re-adds ``NB_COMPTES_FERMES`` --
   training is aborted. A 0.97 AUC built on a leaked feature is worse than no
   model, because it silently fails in production.

2. **Quality checklist (configurable severity).** The notebook's sanity
   checks (row count, churn-rate band, value ranges, no NaN in features),
   turned into machine-readable results so a scheduler can alert on them.

The pipeline calls :func:`validate_snapshot` right after extraction and
before any preprocessing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .. import schema
from ..exceptions import DataValidationError, LeakageError
from ..logging_setup import get_logger

log = get_logger("validation")


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    fatal: bool = False  # a failed fatal check aborts the run


@dataclass
class ValidationReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "", fatal: bool = False) -> None:
        self.results.append(CheckResult(name, passed, detail, fatal))

    @property
    def ok(self) -> bool:
        return all(r.passed for r in self.results if r.fatal)

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and not r.fatal]

    def as_dict(self) -> dict:
        return {
            r.name: {"passed": r.passed, "detail": r.detail, "fatal": r.fatal}
            for r in self.results
        }


def assert_no_leakage(columns: list[str]) -> None:
    """Hard gate: blocklisted features must not be present. Ported from notebook."""
    leaked = sorted(set(schema.LEAKY_FEATURES) & set(columns))
    if leaked:
        raise LeakageError(f"Leaky features present in model inputs: {leaked}")
    log.info("Anti-leakage check passed (no blocklisted features present)")


def validate_snapshot(df: pd.DataFrame) -> ValidationReport:
    """Run the leakage gate and the quality checklist over a raw snapshot."""
    # --- leakage gate: fatal, evaluated first --------------------------
    assert_no_leakage(df.columns.tolist())

    report = ValidationReport()
    report.add("anti_leakage", True, "no blocklisted features", fatal=True)

    # --- required columns: fatal ---------------------------------------
    required = set(schema.ALL_FEATURES) | {schema.TARGET, schema.ID_COLUMN}
    missing = sorted(required - set(df.columns))
    report.add(
        "required_columns_present",
        passed=not missing,
        detail=f"missing: {missing}" if missing else "all present",
        fatal=True,
    )
    if missing:
        _log_report(report)
        raise DataValidationError(f"Snapshot missing required columns: {missing}")

    # --- target sanity: fatal ------------------------------------------
    target = df[schema.TARGET]
    target_binary = set(target.dropna().unique()).issubset({0, 1})
    report.add("target_is_binary", target_binary, fatal=True)

    churn_rate = float(target.mean())
    report.add(
        "churn_rate_in_band",
        passed=0.05 <= churn_rate <= 0.40,
        detail=f"churn_rate={churn_rate:.4f}",
        fatal=False,
    )

    # --- no NaN in modelling columns -----------------------------------
    feature_nulls = int(df[schema.ALL_FEATURES].isnull().sum().sum())
    report.add(
        "features_no_nulls",
        passed=feature_nulls == 0,
        detail=f"{feature_nulls} nulls (will be imputed)",
        fatal=False,
    )
    target_nulls = int(target.isnull().sum())
    report.add("target_no_nulls", passed=target_nulls == 0,
               detail=f"{target_nulls} null labels", fatal=True)

    # --- volume --------------------------------------------------------
    report.add("row_count_min", passed=len(df) >= 50_000,
               detail=f"{len(df):,} rows", fatal=False)

    # --- domain range checks (only when the column exists) -------------
    _range_check(report, df, "AGE", low=18)
    _range_check(report, df, "SCORE_KYC_NUM", low=0, high=5)
    _range_check(report, df, "NB_COMPTES_TOTAL", low=0)

    _log_report(report)
    if not report.ok:
        failed = [r.name for r in report.results if r.fatal and not r.passed]
        raise DataValidationError(f"Fatal validation checks failed: {failed}")
    return report


def _range_check(report: ValidationReport, df: pd.DataFrame, col: str,
                 low: float | None = None, high: float | None = None) -> None:
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce")
    ok = True
    detail = []
    if low is not None:
        ok &= bool(s.min() >= low)
        detail.append(f"min={s.min()}")
    if high is not None:
        ok &= bool(s.max() <= high)
        detail.append(f"max={s.max()}")
    report.add(f"range_{col}", passed=ok, detail=", ".join(detail), fatal=False)


def _log_report(report: ValidationReport) -> None:
    for r in report.results:
        status = "PASS" if r.passed else ("FAIL" if r.fatal else "WARN")
        log.info("check %-26s [%s] %s", r.name, status, r.detail)
