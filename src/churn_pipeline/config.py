"""Configuration loading.

Configuration is layered:

1. Defaults live in ``config/config.yaml`` (checked into source control).
2. Secrets and per-environment values are injected through environment
   variables, referenced in the YAML as ``${VAR}`` or ``${VAR:-default}``.

This keeps credentials out of the repo while letting the same image run in
dev / staging / prod purely through the environment. We deliberately avoid a
heavyweight settings library so the package has a small dependency surface;
dataclasses give us typed, IDE-friendly access without runtime magic.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigError

_ENV_PATTERN = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")


# --------------------------------------------------------------------------
# Nested config sections
# --------------------------------------------------------------------------
@dataclass
class DatabaseConfig:
    """Connection to the cleaned analytics database the ETL feeds into."""

    url: str = "${CHURN_DB_URL:-sqlite:///./analytics.db}"
    source_schema: str = "analytics"
    source_table: str = "customer_features"
    snapshot_column: str = "snapshot_date"
    output_schema: str = "analytics"
    output_table: str = "churn_scores"
    connect_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class SplitConfig:
    test_size: float = 0.20
    calibration_size: float = 0.15  # fraction of the *train* split held out to calibrate
    random_state: int = 42


@dataclass
class ModelConfig:
    # "lightgbm" is the production model selected during experimentation.
    # "random_forest" is a dependency-light scikit-learn fallback used in CI.
    backend: str = "lightgbm"
    params: dict[str, Any] = field(default_factory=dict)
    early_stopping_rounds: int = 50
    # fraction of the training split used as the early-stopping eval set
    eval_size: float = 0.15


@dataclass
class ThresholdConfig:
    # "cost" mirrors the notebook's production choice; "f1" is also available.
    strategy: str = "cost"
    cost_fp: float = 50.0    # TND -- a wasted retention action
    cost_fn: float = 500.0   # TND -- losing a customer (lost lifetime value)
    grid_min: float = 0.05
    grid_max: float = 0.95
    grid_step: float = 0.01


@dataclass
class CalibrationConfig:
    enabled: bool = True
    method: str = "isotonic"  # or "sigmoid"


@dataclass
class RegistryConfig:
    base_dir: str = "./model_registry"


@dataclass
class ScoringConfig:
    write_to_db: bool = False
    write_to_file: bool = True


@dataclass
class Config:
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    registry: RegistryConfig = field(default_factory=RegistryConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Load configuration from a YAML file, with env interpolation.

        If ``path`` is None, falls back to the ``CHURN_CONFIG`` env var and
        then to ``config/config.yaml`` relative to the current directory.
        Missing files are tolerated -- the dataclass defaults apply.
        """
        explicit = path is not None or bool(os.environ.get("CHURN_CONFIG"))
        if path is None:
            path = os.environ.get("CHURN_CONFIG", "config/config.yaml")
        path = Path(path)

        raw: dict[str, Any] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        elif explicit:
            # An explicit path was requested but is absent -- that is an error.
            raise ConfigError(f"Config file not found: {path}")

        raw = _interpolate_env(raw)
        return _from_dict(cls, raw)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _interpolate_env(node: Any) -> Any:
    """Recursively replace ${VAR} / ${VAR:-default} in all string leaves."""
    if isinstance(node, dict):
        return {k: _interpolate_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_interpolate_env(v) for v in node]
    if isinstance(node, str):
        def repl(match: re.Match[str]) -> str:
            name = match.group("name")
            default = match.group("default")
            value = os.environ.get(name)
            if value is not None:
                return value
            if default is not None:
                return default
            raise ConfigError(
                f"Environment variable '{name}' is not set and has no default"
            )
        return _ENV_PATTERN.sub(repl, node)
    return node


def _from_dict(klass: type, data: dict[str, Any]) -> Any:
    """Instantiate a (possibly nested) dataclass from a plain dict."""
    if not is_dataclass(klass):
        return data
    kwargs: dict[str, Any] = {}
    type_hints = {f.name: f.type for f in fields(klass)}
    for f in fields(klass):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = type_hints[f.name]
        # Resolve string annotations (from __future__ annotations) for nesting.
        nested_type = globals().get(hint) if isinstance(hint, str) else hint
        if is_dataclass(nested_type) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(nested_type, value)
        else:
            kwargs[f.name] = value
    return klass(**kwargs)
