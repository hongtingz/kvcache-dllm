"""
kvcache-dllm core source package.
"""

from src.instrumentation import KVDeviationTracker, TOKEN_STATUSES, compute_deviation_metrics
from src.model_utils import load_llada_model_and_tokenizer, patch_llada_model_lm_for_transformers
from src.slurm_config import FIXED_SLURM_ACCOUNT, FIXED_SLURM_DIRECTIVES, FIXED_SLURM_GRES, FIXED_SLURM_PARTITION
from src.testing_utils import create_tiny_llada_model

__all__ = [
    "KVDeviationTracker",
    "TOKEN_STATUSES",
    "compute_deviation_metrics",
    "create_tiny_llada_model",
    "FIXED_SLURM_ACCOUNT",
    "FIXED_SLURM_PARTITION",
    "FIXED_SLURM_GRES",
    "FIXED_SLURM_DIRECTIVES",
    "load_llada_model_and_tokenizer",
    "patch_llada_model_lm_for_transformers",
]
