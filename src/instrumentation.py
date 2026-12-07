"""
KV Cache Instrumentation for Diffusion LLMs (LLaDA).

Measures layer-wise, step-wise, and token-status-wise drift (relative L2 deviation
and cosine deviation) between cached/used K/V tensors and true un-cached K/V tensors.

Memory Rule:
Metrics are computed on the fly per step and tensors are immediately discarded.
Only scalar summaries are retained across steps.
"""

from contextlib import contextmanager
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F


TOKEN_STATUSES: Tuple[str, ...] = (
    "all",
    "prompt",
    "decoded",
    "masked",
    "masked_in_block",
    "masked_future",
)


def compute_deviation_metrics(
    used: torch.Tensor,
    true: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, Optional[float]]:
    """
    Compute relative L2 deviation, cosine similarity, and cosine deviation
    between used and true key or value tensors.

    Args:
        used: (1, H, T, D) tensor fed to attention (batch size must be 1)
        true: (1, H, T, D) true tensor from full recomputation (batch size must be 1)
        mask: Optional boolean mask of shape (T,) or (1, T) selecting tokens
        eps: Small constant for numerical stability

    Returns:
        dict with keys:
            'l2_deviation': ||used - true||_2 / ||true||_2 (0.0 if identical)
            'cosine_similarity': mean cos(u, v) over heads and positions (1.0 if identical)
            'cosine_deviation': 1.0 - cosine_similarity (0.0 if identical)
            'num_tokens': int count of selected tokens
    """
    assert used.shape == true.shape, (
        f"Shape mismatch: used {tuple(used.shape)} vs true {tuple(true.shape)}"
    )
    assert used.dim() == 4, (
        f"compute_deviation_metrics expects 4D tensors (B, H, T, D), got shape {tuple(used.shape)}"
    )
    assert used.shape[0] == 1, (
        f"compute_deviation_metrics only supports batch size 1, got batch size {used.shape[0]} "
        f"(tensor shape {tuple(used.shape)})"
    )

    if mask is not None:
        assert mask.dim() in (1, 2), (
            f"compute_deviation_metrics expects 1D or 2D mask, got shape {tuple(mask.shape)}"
        )
        if mask.dim() == 2:
            assert mask.shape[0] == 1, (
                f"compute_deviation_metrics only supports batch size 1 for 2D mask, "
                f"got batch size {mask.shape[0]} (mask shape {tuple(mask.shape)})"
            )
            mask_1d = mask[0]
        else:
            mask_1d = mask

        assert mask_1d.shape[0] == used.shape[-2], (
            f"Mask length ({mask_1d.shape[0]}) does not match sequence length ({used.shape[-2]})"
        )
        idx = mask_1d.nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            return {
                "l2_deviation": None,
                "cosine_similarity": None,
                "cosine_deviation": None,
                "num_tokens": 0,
            }
        used = used[:, :, idx, :]
        true = true[:, :, idx, :]
        num_tokens = int(len(idx))
    else:
        num_tokens = int(used.shape[-2])
        if num_tokens == 0:
            return {
                "l2_deviation": None,
                "cosine_similarity": None,
                "cosine_deviation": None,
                "num_tokens": 0,
            }

    # Check for bit-identical tensors first (handles no-cache exactness)
    if torch.equal(used, true):
        return {
            "l2_deviation": 0.0,
            "cosine_similarity": 1.0,
            "cosine_deviation": 0.0,
            "num_tokens": num_tokens,
        }

    # Relative L2 deviation: ||used - true||_2 / (||true||_2 + eps)
    diff = used.float() - true.float()
    diff_norm = torch.norm(diff)
    true_norm = torch.norm(true.float())
    l2_dev = (diff_norm / (true_norm + eps)).item()

    # Cosine similarity: mean over heads and positions
    # cosine_similarity along head_dim (dim=-1) -> shape (1, H, |tokens|)
    cos = F.cosine_similarity(used.float(), true.float(), dim=-1)
    mean_cos = cos.mean().item()
    # Clamp cosine similarity to [-1.0, 1.0] to guard against floating-point epsilon
    mean_cos = max(-1.0, min(1.0, mean_cos))
    cos_dev = max(0.0, 1.0 - mean_cos)

    return {
        "l2_deviation": l2_dev,
        "cosine_similarity": mean_cos,
        "cosine_deviation": cos_dev,
        "num_tokens": num_tokens,
    }


def _compute_metrics_all_masks(
    used: torch.Tensor,
    true: torch.Tensor,
    active_masks: Sequence[Tuple[str, np.ndarray, int]],
    eps: float = 1e-12,
) -> Dict[str, Dict[str, Any]]:
    """
    Vectorized single-pass equivalent of calling ``compute_deviation_metrics``
    across all non-empty token-status masks for one layer's K or V tensor.

    Performs at most one fp32 cast and one device-to-host transfer of shape
    ``(4, T)`` per layer instead of slicing and synchronizing per mask.
    """
    assert used.shape == true.shape and used.dim() == 4 and used.shape[0] == 1

    if torch.equal(used, true):
        return {
            status: {
                "l2_deviation": 0.0,
                "cosine_similarity": 1.0,
                "cosine_deviation": 0.0,
                "num_tokens": num_tokens,
            }
            for status, _, num_tokens in active_masks
        }

    used_f = used.float()
    true_f = true.float()
    diff_sq_pos = (used_f - true_f).pow_(2).sum(dim=(0, 1, 3))
    true_sq_pos = true_f.pow(2).sum(dim=(0, 1, 3))
    cos_pos = F.cosine_similarity(used_f, true_f, dim=-1).mean(dim=(0, 1))
    exact_pos = (used == true).all(dim=(0, 1, 3)).to(dtype=torch.float32)

    stats = torch.stack([diff_sq_pos, true_sq_pos, cos_pos, exact_pos], dim=0).cpu().numpy()
    diff_sq_np, true_sq_np, cos_np, exact_np = stats[0], stats[1], stats[2], stats[3]

    out: Dict[str, Dict[str, Any]] = {}
    for status, idx_np, num_tokens in active_masks:
        if bool(np.all(exact_np[idx_np] == 1.0)):
            out[status] = {
                "l2_deviation": 0.0,
                "cosine_similarity": 1.0,
                "cosine_deviation": 0.0,
                "num_tokens": num_tokens,
            }
            continue

        diff_norm = math.sqrt(max(0.0, float(np.sum(diff_sq_np[idx_np], dtype=np.float64))))
        true_norm = math.sqrt(max(0.0, float(np.sum(true_sq_np[idx_np], dtype=np.float64))))
        l2_dev = diff_norm / (true_norm + eps)

        mean_cos = float(np.mean(cos_np[idx_np], dtype=np.float64))
        mean_cos = max(-1.0, min(1.0, mean_cos))
        cos_dev = max(0.0, 1.0 - mean_cos)

        out[status] = {
            "l2_deviation": l2_dev,
            "cosine_similarity": mean_cos,
            "cosine_deviation": cos_dev,
            "num_tokens": num_tokens,
        }
    return out


def _infer_block_bounds(
    x_full: torch.Tensor,
    prompt_len: int,
    block_length: Optional[int],
    mask_id: int,
    replace_position: Optional[torch.Tensor] = None,
    past_key_values: Optional[Any] = None,
) -> Tuple[int, int]:
    """
    Determine [block_start, block_end) for the current denoising step.
    """
    seq_len = x_full.shape[1]

    if replace_position is not None:
        replace_idx = replace_position[0].nonzero(as_tuple=True)[0]
        assert len(replace_idx) > 0, "replace_position has no True entries"
        r_start = int(replace_idx[0].item())
        r_end = int(replace_idx[-1].item()) + 1
        expected_range = torch.arange(r_start, r_end, device=replace_idx.device)
        is_contiguous = bool(torch.equal(replace_idx, expected_range))
        if block_length is None:
            if is_contiguous:
                return r_start, r_end
            return prompt_len, seq_len
        if (
            is_contiguous
            and (r_end - r_start) == block_length
            and r_start >= prompt_len
            and (r_start - prompt_len) % block_length == 0
        ):
            return r_start, r_end
        # Non-contiguous or multi-block replace_position (e.g., dKV-Cache active set):
        # fall through to infer the active block from x_full and block_length.

    if block_length is None:
        return prompt_len, seq_len

    gen_len = seq_len - prompt_len
    assert gen_len % block_length == 0, (
        f"gen_len ({gen_len}) must be divisible by block_length ({block_length})"
    )
    num_blocks = gen_len // block_length
    x0 = x_full[0]
    for nb in range(num_blocks):
        s = prompt_len + nb * block_length
        e = s + block_length
        if (x0[s:e] == mask_id).any():
            if past_key_values is not None and replace_position is None:
                past_len = past_key_values[0][0].shape[-2]
                assert past_len == s, (
                    f"Prefix cache past_len ({past_len}) does not match inferred block_start ({s})"
                )
            return s, e

    return seq_len - block_length, seq_len


class KVDeviationTracker:
    """
    Tracker for monitoring KV tensor drift across denoising steps, layers, and token statuses.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.mode: Optional[str] = None  # 'used', 'true', or None
        self.used_k: Dict[int, torch.Tensor] = {}
        self.used_v: Dict[int, torch.Tensor] = {}
        self.true_k: Dict[int, torch.Tensor] = {}
        self.true_v: Dict[int, torch.Tensor] = {}
        self.records: List[Dict[str, Any]] = []
        self.step_metadata: List[Dict[str, Any]] = []
        self.true_forward_count: int = 0
        self._orig_sdpa: Dict[Any, Any] = {}
        self._is_attached = False
        self._in_true_pass = False
        self._orig_model_forward: Optional[Any] = None

    def attach(self) -> "KVDeviationTracker":
        """Hook into all transformer blocks of the model."""
        if self._is_attached:
            return self

        # Fast-dLLM / LLaDA stores blocks in model.model.transformer.blocks
        blocks = getattr(self.model, "model", self.model)
        transformer = getattr(blocks, "transformer", blocks)
        block_list = list(getattr(transformer, "blocks", []))

        if not block_list:
            # Fallback: scan modules for blocks with _scaled_dot_product_attention
            for mod in self.model.modules():
                if hasattr(mod, "_scaled_dot_product_attention") and hasattr(mod, "layer_id"):
                    block_list.append(mod)

        for block in block_list:
            layer_id = getattr(block, "layer_id", None)
            if layer_id is None:
                continue

            orig_fn = block._scaled_dot_product_attention
            self._orig_sdpa[block] = orig_fn

            def make_hook(lid: int, fn):
                def hooked(q, k, v, *args, **kwargs):
                    if self.mode == "used":
                        # Clone so later in-place writes to past_key/past_value (e.g., dual cache)
                        # cannot mutate the K/V tensors actually used by attention at this step.
                        self.used_k[lid] = k.detach().clone()
                        self.used_v[lid] = v.detach().clone()
                    elif self.mode == "true":
                        self.true_k[lid] = k.detach()
                        self.true_v[lid] = v.detach()
                    return fn(q, k, v, *args, **kwargs)
                return hooked

            block._scaled_dot_product_attention = make_hook(layer_id, orig_fn)

        self._is_attached = True
        return self

    def detach(self):
        """Restore all original attention methods."""
        for block, orig_fn in self._orig_sdpa.items():
            block._scaled_dot_product_attention = orig_fn
        self._orig_sdpa.clear()
        self._is_attached = False

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()

    def start_used_pass(self):
        """Signal that the next forward pass is the used/cached forward pass."""
        self.used_k.clear()
        self.used_v.clear()
        self.mode = "used"

    def end_used_pass(self):
        """End the used forward pass."""
        self.mode = None

    @contextmanager
    def instrument_generation(
        self,
        prompt_len: int,
        block_length: Optional[int] = None,
        mask_id: int = 126336,
    ) -> Iterator["KVDeviationTracker"]:
        """
        Context manager that wraps `model.forward` to instrument Fast-dLLM generation
        functions (`generate`, `generate_with_prefix_cache`, `generate_with_dual_cache`)
        without modifying third-party generation code.

        Reconstructs the full sequence `x` at each cached step, records the exact K/V
        tensors used by attention, runs a full uncached forward pass on `x`, and computes
        deviation metrics on the fly.
        """
        was_attached = self._is_attached
        if not was_attached:
            self.attach()

        orig_forward = self.model.forward
        self._orig_model_forward = orig_forward
        step_idx = 0
        last_full_x: Optional[torch.Tensor] = None

        def wrapped_forward(*args, **kwargs):
            nonlocal step_idx, last_full_x

            if self._in_true_pass:
                return orig_forward(*args, **kwargs)

            input_ids = args[0] if len(args) >= 1 else kwargs.get("input_ids")
            past_key_values = kwargs.get("past_key_values", args[4] if len(args) > 4 else None)
            replace_position = kwargs.get("replace_position", args[10] if len(args) > 10 else None)

            assert input_ids is not None, "instrument_generation requires input_ids"
            assert input_ids.dim() == 2 and input_ids.shape[0] == 1, (
                f"instrument_generation only supports batch size 1 with input_ids shape (1, T), "
                f"got shape {tuple(input_ids.shape)}"
            )

            # Reconstruct the full sequence x_full for this denoising step
            if past_key_values is None:
                x_full = input_ids.detach().clone()
                last_full_x = x_full
            elif replace_position is None:
                assert last_full_x is not None, (
                    "Prefix cache step encountered before an initial full forward pass"
                )
                past_len = past_key_values[0][0].shape[-2]
                assert past_len + input_ids.shape[1] == last_full_x.shape[1], (
                    f"Prefix cache sequence mismatch: past_len ({past_len}) + "
                    f"input_len ({input_ids.shape[1]}) != full_seq_len ({last_full_x.shape[1]})"
                )
                x_full = torch.cat([last_full_x[:, :past_len], input_ids.detach()], dim=1)
                last_full_x = x_full
            else:
                assert last_full_x is not None, (
                    "Dual cache step encountered before an initial full forward pass"
                )
                assert replace_position.dim() == 2 and replace_position.shape[0] == 1, (
                    f"instrument_generation only supports batch size 1 for replace_position, "
                    f"got shape {tuple(replace_position.shape)}"
                )
                assert replace_position.shape[1] == last_full_x.shape[1], (
                    f"replace_position length ({replace_position.shape[1]}) != "
                    f"full_seq_len ({last_full_x.shape[1]})"
                )
                replace_idx = replace_position[0].nonzero(as_tuple=True)[0]
                assert len(replace_idx) == input_ids.shape[1], (
                    f"replace_position count ({len(replace_idx)}) != "
                    f"input_len ({input_ids.shape[1]})"
                )
                x_full = last_full_x.clone()
                x_full[0, replace_idx] = input_ids[0].detach()
                last_full_x = x_full

            block_start, block_end = _infer_block_bounds(
                x_full=x_full,
                prompt_len=prompt_len,
                block_length=block_length,
                mask_id=mask_id,
                replace_position=replace_position,
                past_key_values=past_key_values,
            )

            self.start_used_pass()
            try:
                outputs = orig_forward(*args, **kwargs)
            finally:
                self.end_used_pass()

            step_meta = {
                "input_len": int(input_ids.shape[1]),
                "used_past_kv": past_key_values is not None,
                "used_replace_position": replace_position is not None,
            }
            self.record_step(
                step=step_idx,
                x=x_full,
                prompt_len=prompt_len,
                mask_id=mask_id,
                block_start=block_start,
                block_end=block_end,
                step_meta=step_meta,
            )
            step_idx += 1
            return outputs

        self.model.forward = wrapped_forward
        try:
            yield self
        finally:
            self.model.forward = orig_forward
            self._orig_model_forward = None
            last_full_x = None
            if not was_attached:
                self.detach()

    def record_step(
        self,
        step: int,
        x: torch.Tensor,
        prompt_len: int,
        mask_id: int = 126336,
        block_start: Optional[int] = None,
        block_end: Optional[int] = None,
        step_meta: Optional[Dict[str, Any]] = None,
    ):
        """
        Record deviations for the current denoising step by running a full uncached
        forward pass on `x` and comparing against the captured used K/V tensors.

        Args:
            step: Denoising step index
            x: Current full token sequence tensor of shape (1, seq_len)
            prompt_len: Length of the prompt prefix
            mask_id: Token ID representing [MASK]
            block_start: Inclusive start index of the current decoding block
            block_end: Exclusive end index of the current decoding block
            step_meta: Optional scalar metadata dict to attach to step_metadata
        """
        assert x.dim() == 2 and x.shape[0] == 1, (
            f"record_step only supports batch size 1 with input x of shape (1, seq_len), "
            f"got shape {tuple(x.shape)}"
        )

        if not self.used_k:
            return

        seq_len = x.shape[1]
        assert 0 <= prompt_len <= seq_len, (
            f"prompt_len ({prompt_len}) must be in [0, {seq_len}]"
        )
        if block_start is None:
            block_start = prompt_len
        if block_end is None:
            block_end = seq_len
        assert prompt_len <= block_start <= block_end <= seq_len, (
            f"Invalid block bounds [{block_start}, {block_end}) for "
            f"prompt_len={prompt_len}, seq_len={seq_len}"
        )

        try:
            # Always run the real full forward pass on x without caching to capture true K/V
            rng_state = torch.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

            self.true_k.clear()
            self.true_v.clear()
            prev_in_true = self._in_true_pass
            self._in_true_pass = True
            self.mode = "true"
            try:
                with torch.no_grad():
                    self.model(x, use_cache=False)
                self.true_forward_count += 1
            finally:
                self.mode = None
                self._in_true_pass = prev_in_true
                # Restore RNG state to guarantee zero side effects
                torch.set_rng_state(rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state(cuda_rng_state)

            device = x.device
            x0 = x[0]

            # Token status masks matching the proposal (prompt / decoded / masked)
            # with masked further split into masked_in_block and masked_future.
            prompt_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            prompt_mask[:prompt_len] = True

            gen_mask = ~prompt_mask
            decoded_mask = gen_mask & (x0 != mask_id)
            masked_mask = gen_mask & (x0 == mask_id)

            in_block_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            in_block_mask[block_start:block_end] = True
            masked_in_block_mask = masked_mask & in_block_mask

            future_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            future_mask[block_end:] = True
            masked_future_mask = masked_mask & future_mask

            masks = {
                "all": torch.ones(seq_len, dtype=torch.bool, device=device),
                "prompt": prompt_mask,
                "decoded": decoded_mask,
                "masked": masked_mask,
                "masked_in_block": masked_in_block_mask,
                "masked_future": masked_future_mask,
            }

            assert set(self.used_k.keys()) == set(self.true_k.keys()), (
                f"Layer mismatch between used_k ({sorted(self.used_k.keys())}) "
                f"and true_k ({sorted(self.true_k.keys())})"
            )
            assert set(self.used_v.keys()) == set(self.true_v.keys()), (
                f"Layer mismatch between used_v ({sorted(self.used_v.keys())}) "
                f"and true_v ({sorted(self.true_v.keys())})"
            )

            sorted_layers = sorted(self.used_k.keys())
            first_layer = sorted_layers[0]
            meta = {
                "step": step,
                "seq_len": seq_len,
                "block_start": block_start,
                "block_end": block_end,
                "k_shape": tuple(self.used_k[first_layer].shape),
                "v_shape": tuple(self.used_v[first_layer].shape),
            }
            if step_meta is not None:
                meta.update(step_meta)
            self.step_metadata.append(meta)

            # Precompute non-empty status index arrays once per step (shared across all layers)
            active_masks: List[Tuple[str, np.ndarray, int]] = []
            for status, mask in masks.items():
                idx_np = mask.nonzero(as_tuple=True)[0].cpu().numpy()
                if len(idx_np) > 0:
                    active_masks.append((status, idx_np, int(len(idx_np))))

            # Compute metrics per layer and status, enforcing full sequence alignment
            for layer_id in sorted_layers:
                uk = self.used_k[layer_id]
                tk = self.true_k[layer_id]
                uv = self.used_v[layer_id]
                tv = self.true_v[layer_id]

                assert uk is not tk and uv is not tv, (
                    f"Layer {layer_id} used and true K/V must come from separate forward passes"
                )
                assert uk.shape == tk.shape, (
                    f"Layer {layer_id} K shape mismatch: used {tuple(uk.shape)} vs true {tuple(tk.shape)}"
                )
                assert uv.shape == tv.shape, (
                    f"Layer {layer_id} V shape mismatch: used {tuple(uv.shape)} vs true {tuple(tv.shape)}"
                )
                assert uk.shape[-2] == seq_len and uv.shape[-2] == seq_len, (
                    f"Layer {layer_id} K/V sequence length does not match full sequence length "
                    f"{seq_len}: K={tuple(uk.shape)}, V={tuple(uv.shape)}"
                )

                k_by_status = _compute_metrics_all_masks(uk, tk, active_masks)
                v_by_status = _compute_metrics_all_masks(uv, tv, active_masks)

                for status, _, _ in active_masks:
                    k_metrics = k_by_status[status]
                    v_metrics = v_by_status[status]

                    self.records.append({
                        "step": step,
                        "layer": layer_id,
                        "token_status": status,
                        "num_tokens": k_metrics["num_tokens"],
                        "k_l2_dev": k_metrics["l2_deviation"],
                        "k_cos_dev": k_metrics["cosine_deviation"],
                        "k_cos_sim": k_metrics["cosine_similarity"],
                        "v_l2_dev": v_metrics["l2_deviation"],
                        "v_cos_dev": v_metrics["cosine_deviation"],
                        "v_cos_sim": v_metrics["cosine_similarity"],
                    })
        finally:
            # Memory Rule: immediately discard all full tensors
            self.used_k.clear()
            self.used_v.clear()
            self.true_k.clear()
            self.true_v.clear()

    def clear(self):
        """Clear recorded scalar metrics and temporary buffers."""
        self.records.clear()
        self.step_metadata.clear()
        self.true_forward_count = 0
        self.used_k.clear()
        self.used_v.clear()
        self.true_k.clear()
        self.true_v.clear()
