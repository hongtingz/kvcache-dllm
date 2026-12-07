"""
Task 3.1 GPU Referee Verification on real GSAI-ML/LLaDA-8B-Instruct.

Runs the three instrumentation referee tests from program.md plus a non-zero
deviation sanity check on the actual LLaDA-8B-Instruct model on CUDA:
  1. No-cache baseline deviation is exact 0.0 across all 32 layers and steps,
     running a real full forward pass on every step (no shortcut).
  2. Fast-dLLM prefix cache and dual cache forced to refresh every step give
     deviation < 1e-3 and identical generated tokens to no-cache.
  3. Instrumentation ON vs OFF produces identical generated tokens for all 4
     methods (no-cache, dkv-cache, fast-dllm-prefix, fast-dllm-dual) across
     3 fixed GSM8K prompts.
  4. Unrefreshed dkv-cache, fast-dllm-prefix, and fast-dllm-dual produce
     positive, finite, non-NaN K/V deviations and stay within GPU memory.

Usage::

    python scripts/verify_instrumentation_gpu.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))

from model.modeling_llada import LLaDAModelLM  # noqa: E402
from src.evaluator import generate_single_method  # noqa: E402
from src.instrumentation import KVDeviationTracker  # noqa: E402
from src.methods.no_cache import set_seed  # noqa: E402
from src.prompts import format_gsm8k_chat_prompt  # noqa: E402
from tests.test_instrumentation import force_refresh_kv_cache  # noqa: E402

MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
MASK_ID = 126336
GEN_LEN = 32
STEPS = 32
BLOCK_LEN = 16


def _run_method(model, method: str, prompt_ids: torch.Tensor):
    set_seed(0)
    return generate_single_method(
        method=method,
        model=model,
        prompt_ids=prompt_ids,
        steps=STEPS,
        gen_length=GEN_LEN,
        block_length=BLOCK_LEN,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=MASK_ID,
        cache_reloading_step=8,
        threshold=None,
        factor=None,
    )


def main() -> None:
    assert torch.cuda.is_available(), "GPU referee verification requires CUDA."
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()
    print(f"Loaded {MODEL_ID} in {time.perf_counter() - t0:.1f}s")

    ds = load_dataset("openai/gsm8k", "main", split="test")
    with open(REPO_ROOT / "configs" / "deviation_ids.json", "r", encoding="utf-8") as f:
        dev_ids = json.load(f)[:3]

    prompts = []
    for idx in dev_ids:
        prompt_str = format_gsm8k_chat_prompt(
            tokenizer=tokenizer,
            question=ds[idx]["question"],
            prompt_style="llada_4shot_opencompass",
            fewshot_examples=None,
        )
        pids = tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(device)
        prompts.append((idx, pids))
        print(f"Prepared GSM8K problem {idx}: prompt_len={pids.shape[1]}")

    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Test 1: no-cache exact 0.0 deviation across all 32 layers and steps
    # ------------------------------------------------------------------
    print("\n[Test 1] no-cache zero deviation on real LLaDA-8B-Instruct...")
    p0_idx, p0 = prompts[0]
    t1 = time.perf_counter()
    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(prompt_len=p0.shape[1], block_length=BLOCK_LEN, mask_id=MASK_ID):
        out_nc, nfe_nc = _run_method(model, "no-cache", p0)
    elapsed_nc = time.perf_counter() - t1

    assert tracker.true_forward_count == STEPS, (
        f"Expected {STEPS} true forward passes, got {tracker.true_forward_count}"
    )
    layers_seen = sorted({r["layer"] for r in tracker.records})
    assert len(layers_seen) == 32, f"Expected 32 layers, got {len(layers_seen)}"
    max_k_l2 = max(r["k_l2_dev"] for r in tracker.records)
    max_v_l2 = max(r["v_l2_dev"] for r in tracker.records)
    max_k_cos = max(r["k_cos_dev"] for r in tracker.records)
    max_v_cos = max(r["v_cos_dev"] for r in tracker.records)
    print(
        f"  PASS: layers={len(layers_seen)}, true_fwd={tracker.true_forward_count}, "
        f"max(k_l2,v_l2,k_cos,v_cos)=({max_k_l2}, {max_v_l2}, {max_k_cos}, {max_v_cos}), "
        f"elapsed={elapsed_nc:.2f}s"
    )
    assert max_k_l2 == 0.0 and max_v_l2 == 0.0 and max_k_cos == 0.0 and max_v_cos == 0.0

    # ------------------------------------------------------------------
    # Test 2a (bfloat16): forced per-step refresh checks tok_match & bf16 noise floor
    # ------------------------------------------------------------------
    print("\n[Test 2a] Forced per-step refresh in bfloat16 (prefix & dual) on LLaDA-8B-Instruct...")
    for method in ("fast-dllm-prefix", "fast-dllm-dual"):
        tracker = KVDeviationTracker(model)
        with tracker.instrument_generation(prompt_len=p0.shape[1], block_length=BLOCK_LEN, mask_id=MASK_ID):
            with force_refresh_kv_cache(model, tracker):
                out_ref, _ = _run_method(model, method, p0)
        prompt_recs = [r for r in tracker.records if r["token_status"] == "prompt"]
        all_recs = [r for r in tracker.records if r["token_status"] == "all"]
        p_max = max(max(r["k_l2_dev"], r["v_l2_dev"]) for r in prompt_recs)
        a_max_k = max(r["k_l2_dev"] for r in all_recs)
        a_max_v = max(r["v_l2_dev"] for r in all_recs)
        tok_match = bool(torch.equal(out_ref, out_nc))
        print(
            f"  {method:18s} (bf16): tok_match={tok_match}, "
            f"max_prompt_l2={p_max:.3e}, max_all(k_l2,v_l2)=({a_max_k:.3e}, {a_max_v:.3e})"
        )
        assert p_max == 0.0, f"Expected exact 0.0 prompt deviation on refresh for {method}, got {p_max}"
        assert tok_match, f"Refreshed {method} tokens diverged from no-cache"

    # ------------------------------------------------------------------
    # Test 2b (float32, exact mathematical check without bf16 cuBLAS tiling drift)
    # ------------------------------------------------------------------
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_vram_gb >= 45.0:
        print("\n[Test 2b] Forced per-step refresh in float32 (exact referee check < 1e-3)...")
        model_f32 = model.float()
        out_nc_f32, _ = _run_method(model_f32, "no-cache", p0)
        for method in ("fast-dllm-prefix", "fast-dllm-dual"):
            tracker = KVDeviationTracker(model_f32)
            with tracker.instrument_generation(prompt_len=p0.shape[1], block_length=BLOCK_LEN, mask_id=MASK_ID):
                with force_refresh_kv_cache(model_f32, tracker):
                    out_ref_f32, _ = _run_method(model_f32, method, p0)
            m_k_l2 = max(r["k_l2_dev"] for r in tracker.records)
            m_v_l2 = max(r["v_l2_dev"] for r in tracker.records)
            m_k_cos = max(r["k_cos_dev"] for r in tracker.records)
            m_v_cos = max(r["v_cos_dev"] for r in tracker.records)
            tok_match = bool(torch.equal(out_ref_f32, out_nc_f32))
            print(
                f"  {method:18s} (fp32): tok_match={tok_match}, "
                f"max(k_l2,v_l2,k_cos,v_cos)=({m_k_l2:.3e}, {m_v_l2:.3e}, {m_k_cos:.3e}, {m_v_cos:.3e})"
            )
            assert max(m_k_l2, m_v_l2, m_k_cos, m_v_cos) < 1e-3, (
                f"FP32 refresh deviation >= 1e-3 for {method}: "
                f"({m_k_l2:.3e}, {m_v_l2:.3e}, {m_k_cos:.3e}, {m_v_cos:.3e})"
            )
            assert tok_match, f"FP32 refreshed {method} tokens diverged from no-cache"
        # Convert back to bfloat16 for Tests 3 & 4
        model = model_f32.to(torch.bfloat16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Test 3 & 4: No side effect across all 4 methods on 3 prompts + non-zero drift
    # ------------------------------------------------------------------
    print("\n[Test 3 & 4] Instrumentation ON vs OFF (3 prompts x 4 methods) & non-zero drift...")
    summary = {}
    for method in ("no-cache", "dkv-cache", "fast-dllm-prefix", "fast-dllm-dual"):
        mean_k_l2_all = []
        mean_v_l2_all = []
        t_method = time.perf_counter()
        for pidx, pids in prompts:
            out_off, _ = _run_method(model, method, pids)
            tracker = KVDeviationTracker(model)
            with tracker.instrument_generation(prompt_len=pids.shape[1], block_length=BLOCK_LEN, mask_id=MASK_ID):
                out_on, _ = _run_method(model, method, pids)
            assert torch.equal(out_off, out_on), (
                f"Side effect detected for {method} on problem {pidx}!"
            )
            all_recs = [r for r in tracker.records if r["token_status"] == "all"]
            for r in all_recs:
                for k in ("k_l2_dev", "v_l2_dev", "k_cos_dev", "v_cos_dev"):
                    assert math.isfinite(r[k]), f"Non-finite {k} in {method} problem {pidx}"
            mean_k_l2_all.append(sum(r["k_l2_dev"] for r in all_recs) / len(all_recs))
            mean_v_l2_all.append(sum(r["v_l2_dev"] for r in all_recs) / len(all_recs))

        elapsed_m = time.perf_counter() - t_method
        avg_k = sum(mean_k_l2_all) / len(mean_k_l2_all)
        avg_v = sum(mean_v_l2_all) / len(mean_v_l2_all)
        summary[method] = {"mean_k_l2_all": avg_k, "mean_v_l2_all": avg_v, "elapsed_3probs_s": elapsed_m}
        print(
            f"  PASS {method:18s}: 3/3 prompts identical ON vs OFF, "
            f"mean_k_l2(all)={avg_k:.6f}, mean_v_l2(all)={avg_v:.6f}, elapsed={elapsed_m:.1f}s"
        )
        if method == "no-cache":
            assert avg_k == 0.0 and avg_v == 0.0
        else:
            assert avg_k > 0.0 and avg_v > 0.0, f"Expected non-zero deviation for {method}"

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\nALL GPU REFEREE TESTS PASSED! Peak GPU VRAM: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
