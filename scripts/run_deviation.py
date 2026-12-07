"""
Phase 3 KV-cache deviation runner for LLaDA-8B-Instruct on GSM8K.

Runs a caching method under the LOCKED ``configs/shared.yaml`` settings on the
30-problem deviation set (``configs/deviation_ids.json``), measuring layer-wise,
step-wise, and token-status-wise K/V deviation on the fly against a full
uncached forward pass on the exact same input sequence.

Memory Rule (program.md):
    Full K/V tensors are never saved to disk or retained across steps. Scalar
    deviation records are streamed per problem to
    ``results/raw/<run_id>/deviation_records.jsonl``.

Outputs under ``results/raw/<run_id>/``:
    - ``deviation_records.jsonl``: one JSON object per (problem, step, layer, status)
    - ``predictions.jsonl``: per-problem predictions & correctness (from eval/gsm8k.py)
    - ``metrics.json``: summary accuracy, latency, peak VRAM, and mean deviation stats

Usage::

    python scripts/run_deviation.py \\
        --config configs/shared.yaml \\
        --task 3.2 \\
        --method fast-dllm-prefix \\
        --split deviation \\
        --run-id task_3.2_fast_prefix_dev30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))

from eval.gsm8k import evaluate_predictions  # noqa: E402
from src.evaluator import (  # noqa: E402
    VALID_METHODS,
    _cuda_sync_if_needed,
    generate_single_method,
)
from src.instrumentation import KVDeviationTracker  # noqa: E402
from src.methods.dkv_cache import DEFAULT_CACHE_RELOADING_STEP  # noqa: E402
from src.methods.no_cache import set_seed  # noqa: E402
from src.prompts import (  # noqa: E402
    decode_and_postprocess,
    format_gsm8k_chat_prompt,
    sample_lm_eval_fewshot_indices,
    select_warmup_train_indices,
)

DEVIATION_IDS_PATH = REPO_ROOT / "configs" / "deviation_ids.json"


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def run_gsm8k_deviation(
    model,
    tokenizer,
    method: str,
    prompt_style: str,
    problem_indices: Sequence[int],
    out_dir: Path,
    *,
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
    device: Optional[str] = None,
    dataset_test: Optional[Sequence[Dict[str, str]]] = None,
    dataset_train: Optional[Sequence[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Run instrumented GSM8K evaluation and stream scalar K/V deviation records
    to ``out_dir / 'deviation_records.jsonl'``.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {VALID_METHODS}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if dataset_test is None or dataset_train is None:
        from datasets import load_dataset

        if dataset_test is None:
            dataset_test = load_dataset("openai/gsm8k", "main", split="test")
        if dataset_train is None:
            dataset_train = load_dataset("openai/gsm8k", "main", split="train")

    fewshot_indices: List[int] = []
    fewshot_examples: Optional[List[Dict[str, str]]] = None
    if prompt_style == "lm_eval_5shot":
        fewshot_indices = sample_lm_eval_fewshot_indices(len(dataset_train), 5, seed=1234)
        fewshot_examples = [dataset_train[i] for i in fewshot_indices]
    elif prompt_style == "lm_eval_8shot":
        fewshot_indices = sample_lm_eval_fewshot_indices(len(dataset_train), 8, seed=1234)
        fewshot_examples = [dataset_train[i] for i in fewshot_indices]

    warmup_train_indices = select_warmup_train_indices(
        n_train=len(dataset_train),
        n_warmup=warmup_problems,
        exclude_indices=fewshot_indices,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_jsonl_path = out_dir / "deviation_records.jsonl"

    # 1. Warm-up pass (uninstrumented, excluded from timing, peak VRAM, and deviation records)
    warmup_latency_s = 0.0
    if warmup_train_indices:
        _cuda_sync_if_needed(device)
        t_wu = time.perf_counter()
        for w_idx in warmup_train_indices:
            set_seed(seed)
            w_prompt_str = format_gsm8k_chat_prompt(
                tokenizer=tokenizer,
                question=dataset_train[w_idx]["question"],
                prompt_style=prompt_style,
                fewshot_examples=fewshot_examples,
            )
            w_prompt = tokenizer(w_prompt_str, return_tensors="pt")["input_ids"].to(device)
            generate_single_method(
                method=method,
                model=model,
                prompt_ids=w_prompt,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=temperature,
                remasking=remasking,
                mask_id=mask_id,
                cache_reloading_step=cache_reloading_step,
                threshold=threshold,
                factor=factor,
            )
        _cuda_sync_if_needed(device)
        warmup_latency_s = time.perf_counter() - t_wu

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 2. Instrumented evaluation loop with streaming JSONL output
    responses: List[str] = []
    ground_truths: List[str] = []
    per_problem_raw: List[Dict[str, Any]] = []
    total_latency_s = 0.0
    total_nfe = 0
    total_prompt_len = 0
    total_records = 0
    total_true_forwards = 0

    # Running sums for summary stats by token status
    status_sums: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"k_l2": 0.0, "v_l2": 0.0, "k_cos": 0.0, "v_cos": 0.0, "count": 0.0}
    )

    tracker = KVDeviationTracker(model)
    with dev_jsonl_path.open("w", encoding="utf-8") as dev_f:
        for order_idx, prob_idx in enumerate(problem_indices):
            item = dataset_test[prob_idx]
            question = item["question"]
            ground_truth = item["answer"]

            set_seed(seed)
            prompt_str = format_gsm8k_chat_prompt(
                tokenizer=tokenizer,
                question=question,
                prompt_style=prompt_style,
                fewshot_examples=fewshot_examples,
            )
            prompt_ids = tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(device)
            prompt_len = int(prompt_ids.shape[1])

            tracker.clear()
            _cuda_sync_if_needed(device)
            t0 = time.perf_counter()
            with tracker.instrument_generation(
                prompt_len=prompt_len,
                block_length=block_length,
                mask_id=mask_id,
            ):
                out_ids, nfe = generate_single_method(
                    method=method,
                    model=model,
                    prompt_ids=prompt_ids,
                    steps=steps,
                    gen_length=gen_length,
                    block_length=block_length,
                    temperature=temperature,
                    remasking=remasking,
                    mask_id=mask_id,
                    cache_reloading_step=cache_reloading_step,
                    threshold=threshold,
                    factor=factor,
                )
            _cuda_sync_if_needed(device)
            elapsed = time.perf_counter() - t0

            gen_token_ids = out_ids[0, prompt_len:].tolist()
            response, _ = decode_and_postprocess(
                tokenizer=tokenizer,
                gen_ids=gen_token_ids,
                prompt_style=prompt_style,
            )

            # Stream scalar deviation records immediately and free tracker buffer
            prob_k_l2_all = []
            prob_v_l2_all = []
            for rec in tracker.records:
                rec_out = {"problem_id": int(prob_idx), **rec}
                dev_f.write(json.dumps(rec_out) + "\n")
                st = rec["token_status"]
                status_sums[st]["k_l2"] += float(rec["k_l2_dev"])
                status_sums[st]["v_l2"] += float(rec["v_l2_dev"])
                status_sums[st]["k_cos"] += float(rec["k_cos_dev"])
                status_sums[st]["v_cos"] += float(rec["v_cos_dev"])
                status_sums[st]["count"] += 1.0
                if st == "all":
                    prob_k_l2_all.append(float(rec["k_l2_dev"]))
                    prob_v_l2_all.append(float(rec["v_l2_dev"]))

            n_prob_recs = len(tracker.records)
            total_records += n_prob_recs
            total_true_forwards += int(tracker.true_forward_count)
            tracker.clear()
            dev_f.flush()

            responses.append(response)
            ground_truths.append(ground_truth)
            total_latency_s += elapsed
            total_nfe += int(nfe)
            total_prompt_len += prompt_len

            per_problem_raw.append(
                {
                    "order": order_idx,
                    "problem_id": int(prob_idx),
                    "prompt_len": prompt_len,
                    "nfe": int(nfe),
                    "latency_s": elapsed,
                    "n_deviation_records": n_prob_recs,
                    "mean_k_l2_all": (sum(prob_k_l2_all) / len(prob_k_l2_all)) if prob_k_l2_all else 0.0,
                    "mean_v_l2_all": (sum(prob_v_l2_all) / len(prob_v_l2_all)) if prob_v_l2_all else 0.0,
                    "response": response,
                }
            )
            print(
                f"  [{order_idx + 1:2d}/{len(problem_indices)}] prob={prob_idx:4d} "
                f"plen={prompt_len:4d} elapsed={elapsed:6.1f}s "
                f"mean_k_l2(all)={per_problem_raw[-1]['mean_k_l2_all']:.5f} "
                f"mean_v_l2(all)={per_problem_raw[-1]['mean_v_l2_all']:.5f}",
                flush=True,
            )

    peak_mem_gb = 0.0
    gpu_name = "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        gpu_name = torch.cuda.get_device_name(0)

    # 3. Score with read-only referee eval/gsm8k.py
    scored = evaluate_predictions(responses, ground_truths)
    n_problems = len(problem_indices)
    avg_latency_s = total_latency_s / n_problems if n_problems > 0 else 0.0
    tokens_per_s = (n_problems * gen_length) / total_latency_s if total_latency_s > 0 else 0.0

    per_problem: List[Dict[str, Any]] = []
    for raw, detail in zip(per_problem_raw, scored["details"]):
        merged = dict(raw)
        merged["extracted_pred"] = detail["extracted_pred"]
        merged["extracted_gt"] = detail["extracted_gt"]
        merged["correct"] = detail["correct"]
        per_problem.append(merged)

    mean_dev_by_status: Dict[str, Dict[str, float]] = {}
    for st, acc in sorted(status_sums.items()):
        cnt = max(1.0, acc["count"])
        mean_dev_by_status[st] = {
            "count": int(acc["count"]),
            "mean_k_l2_dev": acc["k_l2"] / cnt,
            "mean_v_l2_dev": acc["v_l2"] / cnt,
            "mean_kv_l2_dev": 0.5 * (acc["k_l2"] + acc["v_l2"]) / cnt,
            "mean_k_cos_dev": acc["k_cos"] / cnt,
            "mean_v_cos_dev": acc["v_cos"] / cnt,
            "mean_kv_cos_dev": 0.5 * (acc["k_cos"] + acc["v_cos"]) / cnt,
        }

    return {
        "method": method,
        "prompt_style": prompt_style,
        "n_problems": n_problems,
        "warmup_problems": len(warmup_train_indices),
        "warmup_train_indices": warmup_train_indices,
        "warmup_latency_s": warmup_latency_s,
        "gen_length": gen_length,
        "steps": steps,
        "block_length": block_length,
        "temperature": temperature,
        "remasking": remasking,
        "mask_id": mask_id,
        "seed": seed,
        "cache_reloading_step": cache_reloading_step if method == "dkv-cache" else None,
        "threshold": threshold,
        "factor": factor,
        "accuracy": scored["accuracy"],
        "correct": scored["correct"],
        "total": scored["total"],
        "tokens_per_s": tokens_per_s,
        "latency_s": avg_latency_s,
        "total_latency_s": total_latency_s,
        "avg_nfe": total_nfe / n_problems if n_problems > 0 else 0.0,
        "avg_prompt_len": total_prompt_len / n_problems if n_problems > 0 else 0.0,
        "peak_mem_gb": peak_mem_gb,
        "gpu_name": gpu_name,
        "total_deviation_records": total_records,
        "total_true_forwards": total_true_forwards,
        "mean_deviation_by_status": mean_dev_by_status,
        "per_problem": per_problem,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 KV-cache deviation analysis on GSM8K.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "shared.yaml")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--task", type=str, default="3.2")
    parser.add_argument("--method", type=str, required=True, choices=VALID_METHODS)
    parser.add_argument("--split", type=str, default="deviation", choices=("smoke", "deviation"))
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of problems")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "results" / "raw")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    with open(DEVIATION_IDS_PATH, "r", encoding="utf-8") as f:
        problem_indices = list(json.load(f))
    if args.split == "smoke":
        problem_indices = problem_indices[:3]
    if args.limit is not None:
        problem_indices = problem_indices[: args.limit]

    model_id = cfg.get("model_id", "GSAI-ML/LLaDA-8B-Instruct")
    prompt_style = cfg.get("prompt_style", "llada_4shot_opencompass")
    gen_length = int(cfg.get("gen_length", 256))
    steps = int(cfg.get("steps", 256))
    block_length = int(cfg.get("block_length", 32))
    temperature = float(cfg.get("temperature", 0.0))
    remasking = str(cfg.get("remasking", "low_confidence"))
    mask_id = int(cfg.get("mask_id", 126336))
    seed = int(cfg.get("seed", 0))
    warmup_problems = int(cfg.get("warmup_problems", 2))
    cache_reloading_step = int(cfg.get("cache_reloading_step", DEFAULT_CACHE_RELOADING_STEP))
    threshold = cfg.get("threshold", None)
    factor = cfg.get("factor", None)

    out_dir = args.out_root / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Deviation Run {args.run_id} (task={args.task}, method={args.method}, n={len(problem_indices)}) ===")
    print(f"Config: {args.config} | device={device} | prompt={prompt_style} | gen_len={gen_length} | steps={steps}")

    from transformers import AutoTokenizer
    from model.modeling_llada import LLaDAModelLM

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    print(f"Model loaded in {time.perf_counter() - t_load:.1f}s")

    result = run_gsm8k_deviation(
        model=model,
        tokenizer=tokenizer,
        method=args.method,
        prompt_style=prompt_style,
        problem_indices=problem_indices,
        out_dir=out_dir,
        gen_length=gen_length,
        steps=steps,
        block_length=block_length,
        temperature=temperature,
        remasking=remasking,
        mask_id=mask_id,
        seed=seed,
        warmup_problems=warmup_problems,
        cache_reloading_step=cache_reloading_step,
        threshold=threshold,
        factor=factor,
        device=device,
    )

    result["run_id"] = args.run_id
    result["task"] = args.task
    result["split"] = args.split
    result["dataset"] = "gsm8k"
    result["model_id"] = model_id
    result["commit"] = _git_short_commit()
    result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    result["config_path"] = str(args.config)

    preds_path = out_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as f:
        for row in result["per_problem"]:
            f.write(json.dumps(row) + "\n")

    metrics_path = out_dir / "metrics.json"
    metrics_payload = dict(result)
    metrics_payload["per_problem"] = [
        {k: v for k, v in row.items() if k != "response"} for row in result["per_problem"]
    ]
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n=== Completed {args.run_id} ===")
    print(f"Accuracy: {result['accuracy']:.2f}% ({result['correct']}/{result['total']})")
    print(f"Avg latency (instrumented): {result['latency_s']:.3f}s | Peak VRAM: {result['peak_mem_gb']:.3f} GB")
    print(f"Total deviation records: {result['total_deviation_records']} | True forwards: {result['total_true_forwards']}")
    for st, vals in result["mean_deviation_by_status"].items():
        print(
            f"  status={st:16s} k_l2={vals['mean_k_l2_dev']:.5f} v_l2={vals['mean_v_l2_dev']:.5f} "
            f"k_cos={vals['mean_k_cos_dev']:.5f} v_cos={vals['mean_v_cos_dev']:.5f} (n={vals['count']})"
        )


if __name__ == "__main__":
    main()
