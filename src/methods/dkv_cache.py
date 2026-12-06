"""
dKV-Cache-Decode ported onto Fast-dLLM's LLaDA model (`modeling_llada.py`).

Algorithm source:
    Ma et al. (2025), "dKV-Cache: The Cache for Diffusion Language Models"
    (arXiv:2505.15781), `third_party/dKV-Cache` commit
    `49a76fcc43b744ec2d960137f216e419317138b1`:
    - `generation_utils/llada_dkv_cache_decode.py`
    - `models/modeling_llada_dkv_cache_decode.py`

Key properties preserved from dKV-Cache-Decode:
    - One-step delayed caching of decoded tokens: tokens decoded at step `i - 1`
      are still recomputed at step `i` (`~prv_transfer_idx`), and their step-`i`
      K/V states are cached and reused starting at step `i + 1`.
    - Periodic full cache refresh every `cache_reloading_step` steps within each
      block (`i == 1` and `i % cache_reloading_step == 0`), plus full reset at
      block boundaries (`i == 0`).
    - Default LLaDA hyperparameters from `third_party/dKV-Cache/README.md`:
      `enable_cache=True`, `cache_reloading_step=8`.

Integration with Fast-dLLM's `modeling_llada.py` and `KVDeviationTracker`:
    - Uses Fast-dLLM's native `replace_position` scatter in `LLaDABlock.attention`
      so pre-RoPE `past_key` and `past_value` remain aligned to full sequence
      order `[0, ..., L - 1]`.
    - Temporarily wraps `block.rotary_emb.forward` during cached steps so queries
      at arbitrary non-contiguous active positions (`~prv_transfer_idx`) receive
      exact positional RoPE while full-sequence keys receive standard `[0..L-1]`
      RoPE. Bidirectional unmasked SDPA is permutation-invariant over the K/V
      axis, so attention outputs match `third_party/dKV-Cache` while exposing
      sequence-aligned `(B, H_kv, L, D)` K/V tensors to `KVDeviationTracker`.
"""

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_CACHE_RELOADING_STEP: int = 8


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Gumbel-max sampling in float64 (matching LLaDA / dKV-Cache / Fast-dLLM).
    Returns `logits` unchanged when `temperature == 0`.
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    Precompute the number of tokens to unmask at each step within a block
    (linear noise schedule, matching dKV-Cache and Fast-dLLM).
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = (
        torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64)
        + base
    )
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : remainder[i]] += 1
    return num_transfer_tokens


def _find_rotary_blocks(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Locate transformer blocks carrying a `rotary_emb` module."""
    inner = getattr(model, "model", model)
    transformer = getattr(inner, "transformer", inner)
    blocks = list(getattr(transformer, "blocks", []))
    if not blocks:
        blocks = [
            mod
            for mod in model.modules()
            if hasattr(mod, "rotary_emb") and mod.rotary_emb is not None
        ]
    return [b for b in blocks if getattr(b, "rotary_emb", None) is not None]


def _apply_rotary_with_positions(
    rotary_emb,
    q: torch.Tensor,
    k: torch.Tensor,
    query_positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to `q` at arbitrary (possibly non-contiguous) sequence indices
    `query_positions` of shape `(B, T_q)`, and to sequence-aligned `k` at
    standard positions `0 .. key_len - 1`.
    """
    if rotary_emb.config.rope_full_precision:
        q_, k_ = q.float(), k.float()
    else:
        q_, k_ = q, k

    with torch.autocast(q.device.type, enabled=False):
        key_len = k_.shape[-2]
        pos_sin, pos_cos = rotary_emb.get_rotary_embedding(key_len, q_.device)
        pos_sin = pos_sin.type_as(q_)
        pos_cos = pos_cos.type_as(q_)

        # pos_sin / pos_cos have shape (1, 1, key_len, head_dim)
        # query_positions has shape (B, T_q) -> gather (B, 1, T_q, head_dim)
        pos_sin_q = pos_sin[0, 0, query_positions].unsqueeze(1)
        pos_cos_q = pos_cos[0, 0, query_positions].unsqueeze(1)

        q_ = rotary_emb.apply_rotary_pos_emb(pos_sin_q, pos_cos_q, q_)
        k_ = rotary_emb.apply_rotary_pos_emb(pos_sin, pos_cos, k_)

    return q_.type_as(q), k_.type_as(k)


@contextmanager
def _dkv_rotary_context(
    model: torch.nn.Module,
) -> Iterator[Dict[str, Optional[torch.Tensor]]]:
    """
    Temporarily wraps each block's `rotary_emb.forward` to support non-contiguous
    query positions during cached dKV-Cache steps while leaving full uncached
    passes (including `KVDeviationTracker`'s true recomputation pass, where
    `block_end_index is None`) completely untouched.
    """
    rotary_state: Dict[str, Optional[torch.Tensor]] = {"query_positions": None}
    orig_forwards = []

    for block in _find_rotary_blocks(model):
        rotary_emb = block.rotary_emb
        orig_forward = rotary_emb.forward
        orig_forwards.append((rotary_emb, orig_forward))

        def make_wrapped(re_mod, orig_fn):
            def wrapped_forward(
                q: torch.Tensor,
                k: torch.Tensor,
                block_end_index: Optional[torch.Tensor] = None,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                q_pos = rotary_state["query_positions"]
                if block_end_index is None or q_pos is None:
                    return orig_fn(q, k, block_end_index)
                return _apply_rotary_with_positions(re_mod, q, k, q_pos)

            return wrapped_forward

        rotary_emb.forward = make_wrapped(rotary_emb, orig_forward)

    try:
        yield rotary_state
    finally:
        rotary_state["query_positions"] = None
        for rotary_emb, orig_forward in orig_forwards:
            rotary_emb.forward = orig_forward


@torch.no_grad()
def generate_with_dkv_cache(
    model,
    prompt: torch.Tensor,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    enable_cache: bool = True,
    cache_reloading_step: int = DEFAULT_CACHE_RELOADING_STEP,
) -> Tuple[torch.Tensor, int]:
    """
    Generate tokens using dKV-Cache-Decode on Fast-dLLM's `LLaDAModelLM`.

    Args:
        model: Fast-dLLM `LLaDAModelLM` instance.
        prompt: Input token IDs of shape `(B, prompt_len)`.
        steps: Total number of denoising steps across all blocks.
        gen_length: Number of tokens to generate.
        block_length: Semi-autoregressive block length (must divide `gen_length`).
        temperature: Gumbel sampling temperature (`0.0` for greedy argmax).
        cfg_scale: Classifier-free guidance scale (`> 0` is not supported with
            dKV-Cache, matching `third_party/dKV-Cache`).
        remasking: Token confidence strategy (`'low_confidence'` or `'random'`).
        mask_id: Token ID for `[MASK]` (`126336` for LLaDA).
        enable_cache: Whether to enable dKV-Cache-Decode reuse (default `True`).
        cache_reloading_step: Cache refresh interval in steps within each block
            (default `8`, matching dKV-Cache's LLaDA README/paper default; set to
            `1` to refresh every step).

    Returns:
        `(x, nfe)` where `x` has shape `(B, prompt_len + gen_length)` and `nfe`
        is the number of model forward evaluations.
    """
    if cfg_scale > 0.0:
        raise NotImplementedError("cfg_scale > 0 is not supported for dKV-Cache.")
    if cache_reloading_step < 1:
        raise ValueError(
            f"cache_reloading_step must be >= 1, got {cache_reloading_step}"
        )

    assert gen_length % block_length == 0, (
        f"gen_length ({gen_length}) must be divisible by block_length ({block_length})"
    )
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0, (
        f"steps ({steps}) must be divisible by num_blocks ({num_blocks})"
    )
    steps_per_block = steps // num_blocks

    B, prompt_len = prompt.shape[0], int(prompt.shape[1])
    seq_len = prompt_len + gen_length

    x = torch.full(
        (B, seq_len), mask_id, dtype=torch.long, device=model.device
    )
    x[:, :prompt_len] = prompt.clone()

    nfe = 0

    with _dkv_rotary_context(model) as rotary_state:
        for num_block in range(num_blocks):
            past_key_values = None
            prv_transfer_idx: Optional[torch.Tensor] = None
            cur_transfer_index: Optional[torch.Tensor] = None

            block_start = prompt_len + num_block * block_length
            block_end = block_start + block_length

            block_mask_index = x[:, block_start:block_end] == mask_id
            num_transfer_tokens = get_num_transfer_tokens(
                block_mask_index, steps_per_block
            )

            for i in range(steps_per_block):
                mask_index = x == mask_id
                active_positions: Optional[torch.Tensor] = None

                if (
                    i % cache_reloading_step != 0
                    and i > 1
                    and enable_cache
                    and prv_transfer_idx is not None
                ):
                    # Active tokens: all masked tokens PLUS tokens decoded at step i - 1
                    # (1-step delayed caching).
                    replace_position = ~prv_transfer_idx
                    active_counts = replace_position.sum(dim=1)
                    if (active_counts > 0).all():
                        assert (active_counts == active_counts[0]).all(), (
                            f"dKV-Cache requires equal active token counts across batch, "
                            f"got {active_counts.tolist()}"
                        )
                        active_positions = torch.nonzero(
                            replace_position, as_tuple=True
                        )[1].view(B, -1)
                        next_x = x[replace_position].view(B, -1)

                        rotary_state["query_positions"] = active_positions
                        try:
                            outputs = model(
                                next_x,
                                past_key_values=past_key_values,
                                use_cache=True,
                                replace_position=replace_position,
                            )
                        finally:
                            rotary_state["query_positions"] = None

                        logits = outputs.logits
                        past_key_values = outputs.past_key_values
                        nfe += 1
                    else:
                        outputs = model(x, use_cache=False)
                        logits = outputs.logits
                        past_key_values = None
                        nfe += 1
                elif i > 0 and enable_cache:
                    # Full forward pass to initialize (i == 1) or reload
                    # (i % cache_reloading_step == 0) the KV cache.
                    outputs = model(x, use_cache=True)
                    logits = outputs.logits
                    past_key_values = outputs.past_key_values
                    nfe += 1
                else:
                    # Step i == 0 of each block (or caching disabled): full uncached pass.
                    outputs = model(x, use_cache=False)
                    logits = outputs.logits
                    past_key_values = None
                    nfe += 1

                logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
                x0 = torch.argmax(logits_with_noise, dim=-1)

                if remasking == "low_confidence":
                    p = F.softmax(logits.to(torch.float64), dim=-1)
                    x0_p = torch.squeeze(
                        torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                    )
                elif remasking == "random":
                    x0_p = torch.rand(
                        (x0.shape[0], x0.shape[1]),
                        device=x0.device,
                        dtype=torch.float64,
                    )
                else:
                    raise NotImplementedError(remasking)

                if active_positions is not None:
                    # Scatter active-token proposals and confidences back to full sequence.
                    refill_x0_p = torch.full(
                        (B, seq_len), -np.inf, device=x0_p.device, dtype=x0_p.dtype
                    )
                    refill_x0_p.scatter_(1, active_positions, x0_p)
                    x0_p = refill_x0_p

                    refill_x0 = torch.full(
                        (B, seq_len), mask_id, device=x0.device, dtype=x0.dtype
                    )
                    refill_x0.scatter_(1, active_positions, x0)
                    x0 = refill_x0

                x0_p[:, block_end:] = -np.inf

                x0 = torch.where(mask_index, x0, x)
                confidence = torch.where(mask_index, x0_p, -np.inf)

                transfer_index = torch.zeros_like(
                    x0, dtype=torch.bool, device=x0.device
                )
                for j in range(B):
                    k = int(num_transfer_tokens[j, i].item())
                    if k > 0:
                        _, select_index = torch.topk(confidence[j], k=k)
                        transfer_index[j, select_index] = True

                x[transfer_index] = x0[transfer_index]
                all_transfer_index = x != mask_id
                prv_transfer_idx, cur_transfer_index = (
                    cur_transfer_index,
                    all_transfer_index,
                )

    return x, nfe
