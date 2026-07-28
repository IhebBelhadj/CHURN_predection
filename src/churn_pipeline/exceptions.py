"""Exception hierarchy for the churn pipeline.

Distinct types let the orchestrator (cron / Airflow / Prefect) distinguish a
data problem -- which should fail loudly and block promotion of a bad model --
from an infrastructure problem -- which is usually retryable.
"""
from __future__ import annotations


class ChurnPipelineError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(ChurnPipelineError):
    """Raised when configuration is missing or malformed."""


class DataExtractionError(ChurnPipelineError):
    """Raised when the analytics snapshot cannot be read."""


class DataValidationError(ChurnPipelineError):
    """Raised when an extracted snapshot fails a quality or leakage check."""


class LeakageError(DataValidationError):
    """Raised specifically when a blocklisted (leaky) feature is present."""


class TrainingError(ChurnPipelineError):
    """Raised when model training fails or produces an unusable model."""


class RegistryError(ChurnPipelineError):
    """Raised when artifacts cannot be written to or read from the registry."""
