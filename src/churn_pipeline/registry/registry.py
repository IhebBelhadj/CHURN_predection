"""Model registry.

Every training run writes an immutable, timestamped directory::

    model_registry/
      runs/
        2026-06-01__20260625T103015Z/
          model.joblib              # calibrated estimator
          preprocessor.joblib       # fitted ChurnPreprocessor
          manifest.json             # config, metrics, threshold, lineage
      latest.json                   # pointer -> the current production run

Immutability matters for audit: a model that scored a customer last quarter
must be reproducible byte-for-byte. The ``latest.json`` pointer is the only
mutable part, advanced only after a run passes validation -- so a failed or
in-progress run never becomes the one scoring real customers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from ..config import RegistryConfig
from ..exceptions import RegistryError
from ..logging_setup import get_logger

log = get_logger("registry")

_MODEL_FILE = "model.joblib"
_PREP_FILE = "preprocessor.joblib"
_MANIFEST_FILE = "manifest.json"
_LATEST_FILE = "latest.json"


@dataclass
class LoadedModel:
    run_id: str
    model: Any
    preprocessor: Any
    manifest: dict[str, Any]

    @property
    def threshold(self) -> float:
        return float(self.manifest["threshold"]["threshold"])

    @property
    def all_features(self) -> list[str]:
        return list(self.manifest["features"]["all_features"])


class ModelRegistry:
    def __init__(self, cfg: RegistryConfig):
        self.base = Path(cfg.base_dir)
        self.runs_dir = self.base / "runs"

    # -- writing ----------------------------------------------------------
    @staticmethod
    def make_run_id(as_of) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"{as_of}__{stamp}"

    def save_run(self, run_id: str, model: Any, preprocessor: Any,
                 manifest: dict[str, Any], promote: bool = True) -> Path:
        run_dir = self.runs_dir / run_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise RegistryError(f"Run {run_id} already exists") from exc

        joblib.dump(model, run_dir / _MODEL_FILE)
        joblib.dump(preprocessor, run_dir / _PREP_FILE)
        with (run_dir / _MANIFEST_FILE).open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, default=str)

        log.info("Saved run artifacts to %s", run_dir)
        if promote:
            self.promote(run_id)
        return run_dir

    def promote(self, run_id: str) -> None:
        """Advance the production pointer to ``run_id``."""
        if not (self.runs_dir / run_id).exists():
            raise RegistryError(f"Cannot promote unknown run: {run_id}")
        self.base.mkdir(parents=True, exist_ok=True)
        payload = {"run_id": run_id, "promoted_at": datetime.now(timezone.utc).isoformat()}
        with (self.base / _LATEST_FILE).open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        log.info("Promoted %s to production (latest)", run_id)

    # -- reading ----------------------------------------------------------
    def latest_run_id(self) -> str:
        pointer = self.base / _LATEST_FILE
        if not pointer.exists():
            raise RegistryError("No promoted model found (latest.json missing)")
        with pointer.open("r", encoding="utf-8") as fh:
            return json.load(fh)["run_id"]

    def load(self, run_id: str | None = None) -> LoadedModel:
        if run_id is None:
            run_id = self.latest_run_id()
        run_dir = self.runs_dir / run_id
        if not run_dir.exists():
            raise RegistryError(f"Run directory not found: {run_dir}")
        model = joblib.load(run_dir / _MODEL_FILE)
        preprocessor = joblib.load(run_dir / _PREP_FILE)
        with (run_dir / _MANIFEST_FILE).open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        return LoadedModel(run_id, model, preprocessor, manifest)
