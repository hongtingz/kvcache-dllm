"""
Fast-dLLM prefix-cache and dual-cache inference wrappers.

Delegates directly to the unmodified upstream implementation in
``third_party/Fast-dLLM/v1/llada/generate.py`` (Wu et al., ICLR 2026,
arXiv:2505.22618).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))


def generate_fast_dllm_prefix(
    model,
    prompt: torch.Tensor,
    steps: int = 256,
    gen_length: int = 256,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    threshold: Optional[float] = None,
    factor: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """Run Fast-dLLM PrefixCache (``generate_with_prefix_cache``)."""
    from generate import generate_with_prefix_cache

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0, "steps must be divisible by gen_length // block_length"

    return generate_with_prefix_cache(
        model=model,
        prompt=prompt,
        steps=steps,
        gen_length=gen_length,
        block_length=block_length,
        temperature=temperature,
        remasking=remasking,
        mask_id=mask_id,
        threshold=threshold,
        factor=factor,
    )


def generate_fast_dllm_dual(
    model,
    prompt: torch.Tensor,
    steps: int = 256,
    gen_length: int = 256,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    threshold: Optional[float] = None,
    factor: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Run Fast-dLLM DualCache (``generate_with_dual_cache``).

    Note: Upstream ``generate_with_dual_cache`` loops ``for i in range(1, steps_per_block)``,
    so even with ``threshold`` enabled, ``steps`` must be large enough (e.g., ``steps=gen_length``)
    for ``steps_per_block >= block_length`` to allow every token in a block to unmask.
    """
    from generate import generate_with_dual_cache

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0, "steps must be divisible by gen_length // block_length"
    steps_per_block = steps // num_blocks
    if threshold is not None and steps_per_block < block_length:
        raise ValueError(
            f"generate_with_dual_cache with threshold={threshold} requires "
            f"steps // num_blocks >= block_length ({steps_per_block} < {block_length}); "
            f"pass steps={gen_length} as in third_party/Fast-dLLM/v1/llada/eval_gsm8k.sh."
        )

    return generate_with_dual_cache(
        model=model,
        prompt=prompt,
        steps=steps,
        gen_length=gen_length,
        block_length=block_length,
        temperature=temperature,
        remasking=remasking,
        mask_id=mask_id,
        threshold=threshold,
        factor=factor,
    )
