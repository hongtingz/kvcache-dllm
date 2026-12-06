"""Inference methods for KV cache reuse comparison in diffusion LLMs."""

from src.methods.dkv_cache import (
    DEFAULT_CACHE_RELOADING_STEP,
    generate_with_dkv_cache,
)
from src.methods.fast_dllm import (
    generate_fast_dllm_dual,
    generate_fast_dllm_prefix,
)
from src.methods.no_cache import (
    format_gsm8k_prompt,
    generate_nocache_single,
    get_nvidia_smi_gpu_name,
    run_gsm8k_nocache,
    set_seed,
)

__all__ = [
    "DEFAULT_CACHE_RELOADING_STEP",
    "format_gsm8k_prompt",
    "generate_fast_dllm_dual",
    "generate_fast_dllm_prefix",
    "generate_nocache_single",
    "generate_with_dkv_cache",
    "get_nvidia_smi_gpu_name",
    "run_gsm8k_nocache",
    "set_seed",
]
