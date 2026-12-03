"""
Testing utilities for CPU-only validation of KV cache instrumentation
and diffusion LLM generation.
"""

import sys
import os
import torch

# Ensure third_party/Fast-dLLM/v1/llada is importable
_fast_dllm_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "third_party", "Fast-dLLM", "v1", "llada")
)
if _fast_dllm_path not in sys.path:
    sys.path.insert(0, _fast_dllm_path)

from model.configuration_llada import LLaDAConfig, BlockType, ActivationType
from model.modeling_llada import LLaDAModelLM


def create_tiny_llada_model(
    n_layers: int = 2,
    d_model: int = 64,
    n_heads: int = 2,
    vocab_size: int = 500,
    max_sequence_length: int = 64,
    mask_id: int = 499,
    seed: int = 42,
) -> LLaDAModelLM:
    """
    Creates a tiny, randomly initialized LLaDA model on CPU for testing.

    Args:
        n_layers: Number of transformer layers (default 2)
        d_model: Hidden dimension (default 64)
        n_heads: Number of attention heads (default 2)
        vocab_size: Vocabulary size (default 500)
        max_sequence_length: Max sequence length (default 64)
        mask_id: ID of the mask token to penalize during random generation
        seed: Random seed for deterministic initialization
    """
    torch.manual_seed(seed)
    config = LLaDAConfig(
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        vocab_size=vocab_size,
        max_sequence_length=max_sequence_length,
        rope=True,
        block_type=BlockType.llama,
        activation_type=ActivationType.silu,
        mlp_hidden_size=d_model * 2,
        init_device="cpu",
    )
    config.use_cache = False
    model = LLaDAModelLM(config, init_params=True)
    model.eval()

    # Wrap forward to penalize mask_id in logits for tiny random model
    # (prevents infinite loop where randomly initialized model unmasks [MASK] to [MASK])
    orig_forward = model.forward

    def penalized_forward(*args, **kwargs):
        outputs = orig_forward(*args, **kwargs)
        if hasattr(outputs, "logits") and outputs.logits is not None:
            outputs.logits[:, :, mask_id] = -float("inf")
        return outputs

    model.forward = penalized_forward
    return model
