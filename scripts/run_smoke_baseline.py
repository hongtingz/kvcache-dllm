"""
Run no-cache baseline on the GSM8K smoke set (first 20 test problems, fixed seed)
for Task 0.6 and save outputs to results/raw/<run_id>/.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import transformers

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.methods.no_cache import get_nvidia_smi_gpu_name, run_gsm8k_nocache
from src.model_utils import load_llada_model_and_tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Run LLaDA-8B-Instruct no-cache baseline on GSM8K smoke set (first 20 problems)."
    )
    parser.add_argument("--run-id", type=str, default="task_0.6_nocache_smoke")
    parser.add_argument("--model-id", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--n-problems", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--remasking", type=str, default="low_confidence")
    parser.add_argument("--mask-id", type=int, default=126336)
    parser.add_argument("--check-imports", action="store_true")
    args = parser.parse_args()

    if args.check_imports:
        print(
            f"Imports OK (torch={torch.__version__}, transformers={transformers.__version__})."
        )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run the GSM8K smoke baseline.")

    gpu_name = get_nvidia_smi_gpu_name()
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({gpu_mem_gb:.2f} GB)")
    print(f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")

    model, tokenizer = load_llada_model_and_tokenizer(
        model_id=args.model_id, device="cuda", torch_dtype=torch.bfloat16
    )

    problem_indices = list(range(args.n_problems))
    result = run_gsm8k_nocache(
        model=model,
        tokenizer=tokenizer,
        problem_indices=problem_indices,
        gen_length=args.gen_length,
        steps=args.steps,
        block_length=args.block_length,
        temperature=args.temperature,
        remasking=args.remasking,
        mask_id=args.mask_id,
        seed=args.seed,
        device="cuda",
        verbose=True,
    )

    raw_dir = REPO_ROOT / "results" / "raw" / args.run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_problem = result.pop("per_problem")
    metrics = {
        "run_id": args.run_id,
        "task": "0.6",
        "model_id": args.model_id,
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        **result,
    }

    with open(raw_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(raw_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in per_problem:
            f.write(json.dumps(row) + "\n")

    smoke_reference = {
        "run_id": args.run_id,
        "model_id": args.model_id,
        "dataset": "gsm8k",
        "split": "test",
        "method": "no-cache",
        "prompt_template": "zero_shot_chat_template",
        "problem_indices": problem_indices,
        "n_problems": args.n_problems,
        "seed": args.seed,
        "gen_length": args.gen_length,
        "steps": args.steps,
        "block_length": args.block_length,
        "temperature": args.temperature,
        "remasking": args.remasking,
        "mask_id": args.mask_id,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "accuracy": metrics["accuracy"],
        "correct": metrics["correct"],
        "total": metrics["total"],
        "per_problem": [
            {
                "problem_id": row["problem_id"],
                "extracted_pred": row["extracted_pred"],
                "extracted_gt": row["extracted_gt"],
                "correct": row["correct"],
            }
            for row in per_problem
        ],
    }

    with open(raw_dir / "smoke_reference.json", "w", encoding="utf-8") as f:
        json.dump(smoke_reference, f, indent=2)

    print("============================================================")
    print(f"Smoke Baseline Summary ({args.run_id})")
    print(f"  Accuracy      : {metrics['accuracy']:.2f}% ({metrics['correct']}/{metrics['total']})")
    print(f"  Mean Latency  : {metrics['latency_s']:.3f} s/problem")
    print(f"  Total Latency : {metrics['total_latency_s']:.3f} s")
    print(f"  Tokens/sec    : {metrics['tokens_per_s']:.2f}")
    print(f"  Peak GPU Mem  : {metrics['peak_mem_gb']:.3f} GB")
    print(f"Saved artifacts to {raw_dir}")


if __name__ == "__main__":
    main()
