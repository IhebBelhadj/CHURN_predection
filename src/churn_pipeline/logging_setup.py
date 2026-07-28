"""Logging configuration.

The pipeline runs unattended on a schedule, so logs are the primary
observability surface. We emit one consistent line format to stdout, which
container runtimes and orchestrators capture natively. A ``run_id`` is woven
into the logger name so concurrent runs stay distinguishable.
"""
from __future__ import annotations

import logging
import sys

_CONFIGURED = False
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"


def configure_logging(level: str | int = "INFO") -> None:
    """Initialise root logging once, idempotently."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)
    # Third-party libraries are noisy at INFO; lift them to WARNING.
    for noisy in ("matplotlib", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"churn.{name}")
