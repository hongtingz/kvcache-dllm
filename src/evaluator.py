"""
Unified GSM8K evaluation harness for Phase 1 (paper settings) and Phase 2 (controlled comparison).

Key guarantees:
- Runs ``warmup_problems`` (default 2) warm-up problems BEFORE the timed evaluation loop
  and strictly excludes them from latency, throughput, peak GPU memory, and accuracy.
- Always scores predictions using the read-only referee scorer ``eval/gsm8k.py``.
- Supports all four Phase 1 methods:
    - ``no-cache``
    - ``dkv-cache``
    - ``fast-dllm-prefix``
    - ``fast-dllm-dual``
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
for _p in (str(REPO_ROOT), str(LLADA_PATH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.gsm8k import evaluate_predictions
from src.methods.dkv_cache import DEFAULT_CACHE_RELOADING_STEP, generate_with_dkv_cache
from src.methods.fast_dllm import generate_fast_dllm_dual, generate_fast_dllm_prefix
from src.methods.no_cache import set_seed
from src.prompts import (
    LM_EVAL_FEWSHOT_SEED,
    decode_and_postprocess,
    format_gsm8k_chat_prompt,
    sample_lm_eval_fewshot_indices,
    select_warmup_train_indices,
)

VALID_METHODS = (
    "no-cache",
    "dkv-cache",
    "fast-dllm-prefix",
    "fast-dllm-dual",
)


def _cuda_sync_if_needed(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def generate_single_method(
    method: str,
    model,
    prompt_ids: torch.Tensor,
    gen_length: int = 256,
    steps: int = 256,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    cache_reloading_step: int = DEFAULT_CACHE_RELOADING_STEP,
    threshold: Optional[float] = None,
    factor: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """Dispatch a single generation call to the requested method."""
    if method == "no-cache":
        from generate import generate

        return generate(
            model=model,
            prompt=prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            threshold=threshold,
            factor=factor,
        )

    if method == "dkv-cache":
        return generate_with_dkv_cache(
            model=model,
            prompt=prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=0.0,
            remasking=remasking,
            mask_id=mask_id,
            enable_cache=True,
            cache_reloading_step=cache_reloading_step,
        )

    if method == "fast-dllm-prefix":
        return generate_fast_dllm_prefix(
            model=model,
            prompt=prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            threshold=threshold,
            factor=factor,
        )

    if method == "fast-dllm-dual":
        return generate_fast_dllm_dual(
            model=model,
            prompt=prompt_ids,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            threshold=threshold,
            factor=factor,
        )

    raise ValueError(f"Unknown method={method!r}; expected one of {VALID_METHODS}")


def run_gsm8k_evaluation(
    model,
    tokenizer,
    method: str,
    prompt_style: str,
    problem_indices: Sequence[int],
    gen_length: int = 256,
    steps: int = 256,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    seed: int = 0,
    warmup_problems: int = 2,
    cache_reloading_step: int = DEFAULT_CACHE_RELOADING_STEP,
    threshold: Optional[float] = None,
    factor: Optional[float] = None,
    fewshot_seed: int = LM_EVAL_FEWSHOT_SEED,
    device: str = "cuda",
    dataset_test: Optional[Sequence[Dict[str, str]]] = None,
    dataset_train: Optional[Sequence[Dict[str, str]]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate ``method`` on ``problem_indices`` of GSM8K test split, running
    ``warmup_problems`` untimed warm-up problems beforehand.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method={method!r}; expected one of {VALID_METHODS}")

    if dataset_test is None or dataset_train is None:
        from datasets import load_dataset

        if dataset_test is None:
            dataset_test = load_dataset("openai/gsm8k", "main", split="test")
        if dataset_train is None:
            dataset_train = load_dataset("openai/gsm8k", "main", split="train")

    fewshot_indices: List[int] = []
    fewshot_examples: Optional[List[Dict[str, str]]] = None
    if prompt_style in ("lm_eval_5shot", "lm_eval_8shot"):
        k = 5 if prompt_style == "lm_eval_5shot" else 8
        fewshot_indices = sample_lm_eval_fewshot_indices(
            n_train=len(dataset_train),
            num_fewshot=k,
            seed=fewshot_seed,
        )
        fewshot_examples = [
            {
                "question": dataset_train[idx]["question"],
                "answer": dataset_train[idx]["answer"],
            }
            for idx in fewshot_indices
        ]

    # --- Warm-up (excluded from accuracy, latency, throughput, and peak memory) ---
    warmup_indices = (
        select_warmup_train_indices(
            n_train=len(dataset_train),
            n_warmup=warmup_problems,
            exclude_indices=fewshot_indices,
        )
        if warmup_problems > 0
        else []
    )
    warmup_latency_s = 0.0
    if warmup_indices:
        set_seed(seed)
        _cuda_sync_if_needed(device)
        t_wu0 = time.perf_counter()
        for w_i, train_idx in enumerate(warmup_indices):
            q_wu = dataset_train[train_idx]["question"]
            prompt_str = format_gsm8k_chat_prompt(
                tokenizer=tokenizer,
                question=q_wu,
                prompt_style=prompt_style,
                fewshot_examples=fewshot_examples,
            )
            prompt_ids = tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(device)
            _ = generate_single_method(
                method=method,
                model=model,
                prompt_ids=prompt_ids,
                gen_length=gen_length,
                steps=steps,
                block_length=block_length,
                temperature=temperature,
                remasking=remasking,
                mask_id=mask_id,
                cache_reloading_step=cache_reloading_step,
                threshold=threshold,
                factor=factor,
            )
            if verbose:
                _cuda_sync_if_needed(device)
                print(
                    f"[warmup {w_i + 1}/{len(warmup_indices)}] "
                    f"train_id={train_idx} prompt_len={prompt_ids.shape[1]}",
                    flush=True,
                )
        _cuda_sync_if_needed(device)
        warmup_latency_s = time.perf_counter() - t_wu0

    # --- Reset peak memory & seed right before the timed evaluation loop ---
    _cuda_sync_if_needed(device)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    set_seed(seed)

    predictions: List[str] = []
    ground_truths: List[str] = []
    per_problem_raw: List[Dict[str, Any]] = []
    total_latency_s = 0.0
    total_gen_tokens = 0
    total_effective_tokens = 0
    total_nfe = 0
    total_prompt_len = 0

    indices = [int(i) for i in problem_indices]
    for k_idx, prob_idx in enumerate(indices):
        sample = dataset_test[prob_idx]
        question = sample["question"]
        gt_answer = sample["answer"]

        prompt_str = format_gsm8k_chat_prompt(
            tokenizer=tokenizer,
            question=question,
            prompt_style=prompt_style,
            fewshot_examples=fewshot_examples,
        )
        prompt_ids = tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(device)
        prompt_len = int(prompt_ids.shape[1])

        _cuda_sync_if_needed(device)
        t0 = time.perf_counter()
        out_ids, nfe = generate_single_method(
            method=method,
            model=model,
            prompt_ids=prompt_ids,
            gen_length=gen_length,
            steps=steps,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            cache_reloading_step=cache_reloading_step,
            threshold=threshold,
            factor=factor,
        )
        _cuda_sync_if_needed(device)
        dt = time.perf_counter() - t0

        gen_ids = out_ids[0, prompt_len:].tolist()
        gen_text, eff_tokens = decode_and_postprocess(
            tokenizer=tokenizer,
            gen_ids=gen_ids,
            prompt_style=prompt_style,
        )

        predictions.append(gen_text)
        ground_truths.append(gt_answer)
        total_latency_s += dt
        total_gen_tokens += len(gen_ids)
        total_effective_tokens += eff_tokens
        total_nfe += int(nfe)
        total_prompt_len += prompt_len

        per_problem_raw.append(
            {
                "problem_id": prob_idx,
                "prompt_len": prompt_len,
                "gen_len": len(gen_ids),
                "effective_gen_tokens": eff_tokens,
                "nfe": int(nfe),
                "latency_s": round(dt, 4),
                "question": question,
                "ground_truth": gt_answer,
                "generation": gen_text,
            }
        )

        if verbose:
            print(
                f"[{k_idx + 1}/{len(indices)}] id={prob_idx} prompt_len={prompt_len} "
                f"nfe={nfe} eff_tok={eff_tokens} latency={dt:.2f}s",
                flush=True,
            )

    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if str(device).startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )

    eval_res = evaluate_predictions(predictions, ground_truths)
    for row, detail in zip(per_problem_raw, eval_res["details"]):
        row["extracted_pred"] = detail["extracted_pred"]
        row["extracted_gt"] = detail["extracted_gt"]
        row["correct"] = detail["correct"]

    n = len(indices)
    mean_latency_s = total_latency_s / n if n > 0 else 0.0
    tokens_per_s = total_gen_tokens / total_latency_s if total_latency_s > 0 else 0.0
    effective_tokens_per_s = (
        total_effective_tokens / total_latency_s if total_latency_s > 0 else 0.0
    )
    avg_nfe = total_nfe / n if n > 0 else 0.0
    avg_prompt_len = total_prompt_len / n if n > 0 else 0.0

    return {
        "method": method,
        "dataset": "gsm8k",
        "prompt_style": prompt_style,
        "fewshot_indices": fewshot_indices,
        "warmup_problems": len(warmup_indices),
        "warmup_train_indices": warmup_indices,
        "warmup_latency_s": round(warmup_latency_s, 4),
        "n_problems": n,
        "problem_indices": indices,
        "seed": seed,
        "gen_length": gen_length,
        "steps": steps,
        "block_length": block_length,
        "temperature": temperature,
        "remasking": remasking,
        "mask_id": mask_id,
        "cache_reloading_step": cache_reloading_step if method == "dkv-cache" else None,
        "threshold": threshold,
        "factor": factor,
        "accuracy": eval_res["accuracy"],
        "correct": eval_res["correct"],
        "total": eval_res["total"],
        "latency_s": round(mean_latency_s, 4),
        "total_latency_s": round(total_latency_s, 4),
        "tokens_per_s": round(tokens_per_s, 2),
        "effective_tokens_per_s": round(effective_tokens_per_s, 2),
        "avg_nfe": round(avg_nfe, 2),
        "avg_prompt_len": round(avg_prompt_len, 2),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "per_problem": per_problem_raw,
    }
