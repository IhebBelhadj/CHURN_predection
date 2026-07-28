"""Production churn-prediction training & scoring pipeline.

Ported and hardened from the Etape 4 ML experimentation notebook.
"""
from .config import Config
from .pipeline import run_training

__version__ = "0.1.0"
__all__ = ["Config", "run_training", "__version__"]
