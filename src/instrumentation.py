"""
KV Cache Instrumentation for Diffusion LLMs (LLaDA).

Measures layer-wise, step-wise, and token-status-wise drift (relative L2 deviation
and cosine deviation) between cached/used K/V tensors and true un-cached K/V tensors.

Memory Rule:
Metrics are computed on the fly per step and tensors are immediately discarded.
Only scalar summaries are retained across steps.
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn.functional as F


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
        used: (B, H, T, D) tensor fed to attention
        true: (B, H, T, D) true tensor from full recomputation
        mask: Optional boolean mask of shape (T,) or (B, T) selecting tokens
        eps: Small constant for numerical stability

    Returns:
        dict with keys:
            'l2_deviation': ||used - true||_2 / ||true||_2 (0.0 if identical)
            'cosine_similarity': mean cos(u, v) over heads and positions (1.0 if identical)
            'cosine_deviation': 1.0 - cosine_similarity (0.0 if identical)
            'num_tokens': int count of selected tokens
    """
    assert used.shape == true.shape, f"Shape mismatch: {used.shape} vs {true.shape}"

    if mask is not None:
        if mask.dim() == 1:
            idx = mask.nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                return {
                    "l2_deviation": None,
                    "cosine_similarity": None,
                    "cosine_deviation": None,
                    "num_tokens": 0,
                }
            used = used[:, :, idx, :]
            true = true[:, :, idx, :]
            num_tokens = len(idx)
        else:
            # 2D mask (B, T)
            flat_mask = mask.view(-1)
            if not flat_mask.any():
                return {
                    "l2_deviation": None,
                    "cosine_similarity": None,
                    "cosine_deviation": None,
                    "num_tokens": 0,
                }
            # Mask along seq dim
            idx = mask[0].nonzero(as_tuple=True)[0]
            used = used[:, :, idx, :]
            true = true[:, :, idx, :]
            num_tokens = len(idx)
    else:
        num_tokens = used.shape[-2]

    # Check for bit-identical tensors first (handles no-cache exactness)
    if torch.equal(used, true):
        return {
            "l2_deviation": 0.0,
            "cosine_similarity": 1.0,
            "cosine_deviation": 0.0,
            "num_tokens": num_tokens,
        }

    # Relative L2 deviation: ||used - true||_2 / (||true||_2 + eps)
    diff = used - true
    diff_norm = torch.norm(diff.float())
    true_norm = torch.norm(true.float())
    l2_dev = (diff_norm / (true_norm + eps)).item()

    # Cosine similarity: mean over heads and positions
    # cosine_similarity along head_dim (dim=-1) -> shape (B, H, |tokens|)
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
        self._orig_sdpa: Dict[Any, Any] = {}
        self._is_attached = False

    def attach(self) -> "KVDeviationTracker":
        """Hook into all transformer blocks of the model."""
        if self._is_attached:
            return self

        # Fast-dLLM / LLaDA stores blocks in model.model.transformer.blocks
        blocks = getattr(self.model, "model", self.model)
        transformer = getattr(blocks, "transformer", blocks)
        block_list = getattr(transformer, "blocks", [])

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
                        self.used_k[lid] = k.detach()
                        self.used_v[lid] = v.detach()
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
        self.mode = "used"

    def end_used_pass(self):
        """End the used forward pass."""
        self.mode = None

    def record_step(
        self,
        step: int,
        x: torch.Tensor,
        prompt_len: int,
        mask_id: int = 126336,
        is_no_cache: bool = False,
    ):
        """
        Record deviations for the current denoising step.

        Args:
            step: Denoising step index
            x: Current token sequence tensor of shape (B, T)
            prompt_len: Length of the prompt prefix
            mask_id: Token ID representing [MASK]
            is_no_cache: If True, used tensors are identical to true tensors
        """
        if not self.used_k:
            return

        if is_no_cache:
            # When running without cache, used K/V are bit-identical to true K/V
            self.true_k = self.used_k
            self.true_v = self.used_v
        else:
            # Full forward pass on x without caching to capture true K/V
            rng_state = torch.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

            self.mode = "true"
            with torch.no_grad():
                self.model(x, use_cache=False)
            self.mode = None

            # Restore RNG state to guarantee zero side effects
            torch.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)

        seq_len = x.shape[1]
        device = x.device

        # Token status masks
        masks = {
            "all": torch.ones(seq_len, dtype=torch.bool, device=device),
            "prefix": torch.zeros(seq_len, dtype=torch.bool, device=device),
            "preserved": (x[0] != mask_id).clone(),
            "remasked": (x[0] == mask_id).clone(),
        }
        masks["prefix"][:prompt_len] = True
        masks["preserved"][:prompt_len] = False
        masks["remasked"][:prompt_len] = False

        # Compute metrics per layer and status
        for layer_id in sorted(self.used_k.keys()):
            uk = self.used_k[layer_id]
            tk = self.true_k.get(layer_id, uk)
            uv = self.used_v[layer_id]
            tv = self.true_v.get(layer_id, uv)

            # Ensure tensors span the required sequence length
            t_len = min(uk.shape[-2], tk.shape[-2], seq_len)
            uk_trimmed = uk[:, :, :t_len, :]
            tk_trimmed = tk[:, :, :t_len, :]
            uv_trimmed = uv[:, :, :t_len, :]
            tv_trimmed = tv[:, :, :t_len, :]

            for status, mask in masks.items():
                m = mask[:t_len]
                if not m.any():
                    continue

                k_metrics = compute_deviation_metrics(uk_trimmed, tk_trimmed, m)
                v_metrics = compute_deviation_metrics(uv_trimmed, tv_trimmed, m)

                if k_metrics["num_tokens"] == 0:
                    continue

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

        # Memory Rule: immediately discard all full tensors
        self.used_k.clear()
        self.used_v.clear()
        self.true_k.clear()
        self.true_v.clear()

    def clear(self):
        """Clear recorded scalar metrics."""
        self.records.clear()
        self.used_k.clear()
        self.used_v.clear()
        self.true_k.clear()
        self.true_v.clear()
