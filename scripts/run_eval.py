"""
Unified GSM8K evaluation CLI for Phase 1 (paper settings) and Phase 2 (controlled comparison).

Examples:
    python scripts/run_eval.py --config configs/phase1_nocache.yaml --split smoke --run-id task_1.1_nocache_smoke
    python scripts/run_eval.py --config configs/phase1_nocache.yaml --split comparison --run-id task_1.1_nocache_200
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import transformers
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluator import VALID_METHODS, run_gsm8k_evaluation
from src.methods.dkv_cache import DEFAULT_CACHE_RELOADING_STEP
from src.methods.no_cache import get_nvidia_smi_gpu_name
from src.model_utils import load_llada_model_and_tokenizer
from src.prompts import LM_EVAL_FEWSHOT_SEED, VALID_PROMPT_STYLES


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def resolve_problem_indices(split: str) -> List[int]:
    if split == "smoke":
        return list(range(20))
    if split == "comparison":
        with open(REPO_ROOT / "configs" / "gsm8k_ids.json", "r", encoding="utf-8") as f:
            return [int(x) for x in json.load(f)]
    if split == "deviation":
        with open(REPO_ROOT / "configs" / "deviation_ids.json", "r", encoding="utf-8") as f:
            return [int(x) for x in json.load(f)]
    raise ValueError(
        f"Unknown split={split!r}; expected one of ('smoke', 'comparison', 'deviation')"
    )


def load_config(config_path: str | None) -> Dict[str, Any]:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Run LLaDA-8B-Instruct GSM8K evaluation with warm-up exclusion."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--method", type=str, choices=VALID_METHODS, default=None)
    parser.add_argument("--prompt-style", type=str, choices=VALID_PROMPT_STYLES, default=None)
    parser.add_argument(
        "--split",
        type=str,
        choices=("smoke", "comparison", "deviation"),
        default=None,
    )
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--gen-length", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--block-length", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--remasking", type=str, default=None)
    parser.add_argument("--mask-id", type=int, default=None)
    parser.add_argument("--cache-reloading-step", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--factor", type=float, default=None)
    parser.add_argument("--warmup-problems", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fewshot-seed", type=int, default=None)
    parser.add_argument("--check-imports", action="store_true")
    args = parser.parse_args()

    if args.check_imports:
        print(
            f"Imports OK (torch={torch.__version__}, transformers={transformers.__version__})."
        )
        return

    cfg = load_config(args.config)

    def pick(key: str, cli_val: Any, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if key in cfg:
            return cfg[key]
        return default

    run_id = pick("run_id", args.run_id, None)
    task = str(pick("task", args.task, "unknown"))
    method = pick("method", args.method, None)
    prompt_style = pick("prompt_style", args.prompt_style, None)
    split = pick("split", args.split, "smoke")
    model_id = pick("model_id", args.model_id, "GSAI-ML/LLaDA-8B-Instruct")
    gen_length = int(pick("gen_length", args.gen_length, 256))
    steps = int(pick("steps", args.steps, 256))
    block_length = int(pick("block_length", args.block_length, 32))
    temperature = float(pick("temperature", args.temperature, 0.0))
    remasking = str(pick("remasking", args.remasking, "low_confidence"))
    mask_id = int(pick("mask_id", args.mask_id, 126336))
    cache_reloading_step = int(
        pick("cache_reloading_step", args.cache_reloading_step, DEFAULT_CACHE_RELOADING_STEP)
    )
    threshold = pick("threshold", args.threshold, None)
    if threshold is not None:
        threshold = float(threshold)
    factor = pick("factor", args.factor, None)
    if factor is not None:
        factor = float(factor)
    warmup_problems = int(pick("warmup_problems", args.warmup_problems, 2))
    seed = int(pick("seed", args.seed, 0))
    fewshot_seed = int(pick("fewshot_seed", args.fewshot_seed, LM_EVAL_FEWSHOT_SEED))

    if not run_id or not method or not prompt_style:
        raise ValueError("--run-id, --method, and --prompt-style must be set (via CLI or --config).")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run LLaDA-8B-Instruct evaluation.")

    gpu_name = get_nvidia_smi_gpu_name()
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    commit = _get_git_commit()
    problem_indices = resolve_problem_indices(split)

    print("============================================================")
    print(f"Run ID        : {run_id} (task={task}, split={split}, n={len(problem_indices)})")
    print(f"Method        : {method} | prompt_style={prompt_style}")
    print(
        f"Hyperparams   : gen_len={gen_length}, steps={steps}, block={block_length}, "
        f"temp={temperature}, remasking={remasking}, warmup={warmup_problems}, seed={seed}"
    )
    if method == "dkv-cache":
        print(f"dKV-Cache     : cache_reloading_step={cache_reloading_step}")
    if method in ("fast-dllm-prefix", "fast-dllm-dual"):
        print(f"Fast-dLLM     : threshold={threshold}, factor={factor}")
    print(f"GPU           : {gpu_name} ({gpu_mem_gb:.2f} GB)")
    print(
        f"Versions      : torch={torch.__version__} | transformers={transformers.__version__} "
        f"| commit={commit}"
    )
    print("============================================================", flush=True)

    model, tokenizer = load_llada_model_and_tokenizer(
        model_id=model_id,
        device="cuda",
        torch_dtype=torch.bfloat16,
    )

    result = run_gsm8k_evaluation(
        model=model,
        tokenizer=tokenizer,
        method=method,
        prompt_style=prompt_style,
        problem_indices=problem_indices,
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
        fewshot_seed=fewshot_seed,
        device="cuda",
        verbose=True,
    )

    raw_dir = REPO_ROOT / "results" / "raw" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_problem = result.pop("per_problem")
    metrics = {
        "run_id": run_id,
        "task": task,
        "split": split,
        "config_path": args.config,
        "model_id": model_id,
        "git_commit": commit,
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "published_paper": cfg.get("published_paper"),
        "published_table": cfg.get("published_table"),
        "published_accuracy": cfg.get("published_accuracy"),
        "published_note": cfg.get("published_note"),
        **result,
    }

    with open(raw_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(raw_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in per_problem:
            f.write(json.dumps(row) + "\n")

    print("============================================================")
    print(f"Summary ({run_id})")
    print(
        f"  Accuracy      : {metrics['accuracy']:.2f}% "
        f"({metrics['correct']}/{metrics['total']})"
    )
    if metrics.get("published_accuracy") is not None:
        gap = metrics["accuracy"] - float(metrics["published_accuracy"])
        print(
            f"  Published     : {metrics['published_accuracy']}% "
            f"(gap: {gap:+.2f} pp) [{metrics.get('published_table')}]"
        )
    print(f"  Warm-up       : {metrics['warmup_problems']} problems ({metrics['warmup_latency_s']:.2f} s, excluded)")
    print(f"  Mean Latency  : {metrics['latency_s']:.3f} s/problem (total {metrics['total_latency_s']:.2f} s)")
    print(f"  Tokens/sec    : {metrics['tokens_per_s']:.2f} (effective non-EOS: {metrics['effective_tokens_per_s']:.2f})")
    print(f"  Avg NFE       : {metrics['avg_nfe']:.2f} | Avg Prompt Len: {metrics['avg_prompt_len']:.1f}")
    print(f"  Peak GPU Mem  : {metrics['peak_mem_gb']:.3f} GB")
    print(f"Saved artifacts to {raw_dir}", flush=True)


if __name__ == "__main__":
    main()
