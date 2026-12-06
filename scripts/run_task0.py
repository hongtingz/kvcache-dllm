"""
Execution script for Task 0.1 and Task 0.5 on Duke DCC.

Task 0.1: Check GPU name, memory, CUDA and torch versions, free disk.
Task 0.5: Generate one GSM8K answer with LLaDA-8B-Instruct (no cache), measure execution time and peak memory.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))

from eval.gsm8k import extract_ground_truth, extract_prediction, is_correct
from generate import generate
from src.model_utils import load_llada_model_and_tokenizer


def get_nvidia_smi_gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if lines:
            return lines[0]
    except Exception:
        pass
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"


def main():
    parser = argparse.ArgumentParser(description="Run Task 0.1 and Task 0.5")
    parser.add_argument(
        "--run-id",
        type=str,
        default="task_0.5_baseline_smoke",
        help="Run ID for saving metrics under results/raw/<run_id>/",
    )
    parser.add_argument(
        "--check-imports",
        action="store_true",
        help="Verify imports and exit.",
    )
    args = parser.parse_args()

    if args.check_imports:
        print(f"Imports OK (torch={torch.__version__}, transformers={transformers.__version__}).")
        return

    print("============================================================")
    print("TASK 0.1: MACHINE AND GPU ENVIRONMENT CHECK")
    print("============================================================")

    cuda_available = torch.cuda.is_available()
    print(f"PyTorch version      : {torch.__version__}")
    print(f"Transformers version : {transformers.__version__}")
    print(f"CUDA available       : {cuda_available}")

    if not cuda_available:
        raise RuntimeError("No GPU available! Task 0.1 requires CUDA GPU.")

    gpu_name = get_nvidia_smi_gpu_name()
    torch_gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_bytes = torch.cuda.get_device_properties(0).total_memory
    gpu_mem_gb = gpu_mem_bytes / (1024**3)
    cuda_version = torch.version.cuda

    total_repo, used_repo, free_repo = shutil.disk_usage(REPO_ROOT)
    free_repo_gb = free_repo / (1024**3)

    work_dir = Path("/work/hz365")
    if work_dir.exists():
        _, _, free_work = shutil.disk_usage(work_dir)
        free_work_gb = free_work / (1024**3)
    else:
        free_work_gb = free_repo_gb

    print(f"GPU Name (smi)  : {gpu_name}")
    print(f"GPU Name (torch): {torch_gpu_name}")
    print(f"GPU Total Mem   : {gpu_mem_gb:.2f} GB")
    print(f"CUDA Version    : {cuda_version}")
    print(f"Free Disk (Repo): {free_repo_gb:.2f} GB")
    print(f"Free Disk (Work): {free_work_gb:.2f} GB")

    if gpu_mem_gb < 24.0:
        raise RuntimeError(
            f"GPU memory ({gpu_mem_gb:.2f} GB) is below the required 24 GB threshold!"
        )

    print("Task 0.1 passed: GPU memory is >= 24 GB.")

    print("\n============================================================")
    print("TASK 0.5: UNCACHED GENERATION ON ONE GSM8K PROBLEM")
    print("============================================================")

    model_id = "GSAI-ML/LLaDA-8B-Instruct"
    print(f"Loading model '{model_id}'...")
    model, tokenizer = load_llada_model_and_tokenizer(
        model_id=model_id, device="cuda", torch_dtype=torch.bfloat16
    )

    print("Loading GSM8K test set sample 0...")
    gsm8k_dataset = load_dataset("openai/gsm8k", "main", split="test")
    sample = gsm8k_dataset[0]
    question = sample["question"]
    ground_truth = sample["answer"]

    print(f"\nQuestion:\n{question}\n")
    print(f"Ground Truth:\n{ground_truth}\n")

    chat_prompt = [{"role": "user", "content": question}]
    formatted_prompt = tokenizer.apply_chat_template(
        chat_prompt, add_generation_prompt=True, tokenize=False
    )
    prompt_ids = tokenizer(formatted_prompt, return_tensors="pt")["input_ids"].to(
        "cuda"
    )

    gen_length = 256
    steps = 128
    block_length = 128

    print(f"Prompt length : {prompt_ids.shape[1]} tokens")
    print(
        f"Generating {gen_length} tokens with steps={steps}, block_length={block_length} (no cache)..."
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    out_ids, nfe = generate(
        model=model,
        prompt=prompt_ids,
        steps=steps,
        gen_length=gen_length,
        block_length=block_length,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=126336,
    )

    torch.cuda.synchronize()
    elapsed_time_s = time.perf_counter() - start_time
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

    gen_ids = out_ids[0, prompt_ids.shape[1] :]
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    tokens_generated = len(gen_ids)
    tokens_per_s = tokens_generated / elapsed_time_s

    extracted_pred = extract_prediction(generated_text)
    extracted_gt = extract_ground_truth(ground_truth)
    correct = is_correct(generated_text, ground_truth)

    print(f"\nGenerated Output:\n{generated_text}\n")
    print(f"Extracted Pred  : {extracted_pred}")
    print(f"Extracted GT    : {extracted_gt}")
    print(f"Correct         : {correct}")
    print(f"Elapsed Time    : {elapsed_time_s:.2f} s")
    print(f"Peak Memory     : {peak_mem_gb:.2f} GB")
    print(f"Tokens/sec      : {tokens_per_s:.2f}")
    print(f"Number of NFEs  : {nfe}")

    run_id = args.run_id
    raw_dir = REPO_ROOT / "results" / "raw" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "run_id": run_id,
        "task": "0.5",
        "method": "no-cache",
        "dataset": "gsm8k",
        "n_problems": 1,
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "cuda_version": cuda_version,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "free_disk_repo_gb": round(free_repo_gb, 2),
        "free_disk_work_gb": round(free_work_gb, 2),
        "prompt_tokens": prompt_ids.shape[1],
        "gen_length": gen_length,
        "steps": steps,
        "block_length": block_length,
        "elapsed_time_s": round(elapsed_time_s, 3),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "tokens_per_s": round(tokens_per_s, 2),
        "nfe": nfe,
        "extracted_pred": extracted_pred,
        "extracted_gt": extracted_gt,
        "correct": correct,
        "accuracy": 100.0 if correct else 0.0,
        "question": question,
        "ground_truth": ground_truth,
        "generated_text": generated_text,
    }

    with open(raw_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved metrics to {raw_dir / 'metrics.json'}")
    print("Task 0.1 and Task 0.5 completed successfully.")


if __name__ == "__main__":
    main()
