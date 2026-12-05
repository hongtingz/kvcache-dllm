"""
Execution script for Task 0.1 and Task 0.5 on Duke DCC.

Task 0.1: Check GPU name, memory, CUDA and torch versions, free disk.
Task 0.5: Generate one GSM8K answer with LLaDA-8B-Instruct (no cache), measure execution time and peak memory.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))

from generate import generate
from model.modeling_llada import LLaDAModelLM


def main():
    print("============================================================")
    print("TASK 0.1: MACHINE AND GPU ENVIRONMENT CHECK")
    print("============================================================")

    cuda_available = torch.cuda.is_available()
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {cuda_available}")

    if not cuda_available:
        raise RuntimeError("No GPU available! Task 0.1 requires CUDA GPU.")

    gpu_name = torch.cuda.get_device_name(0)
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

    print(f"GPU Name        : {gpu_name}")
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
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = (
        LLaDAModelLM.from_pretrained(
            model_id, trust_remote_code=False, torch_dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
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

    print(f"\nGenerated Output:\n{generated_text}\n")
    print(f"Elapsed Time    : {elapsed_time_s:.2f} s")
    print(f"Peak Memory     : {peak_mem_gb:.2f} GB")
    print(f"Tokens/sec      : {tokens_per_s:.2f}")
    print(f"Number of NFEs  : {nfe}")

    run_id = "task_0.5_baseline_smoke"
    raw_dir = REPO_ROOT / "results" / "raw" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "run_id": run_id,
        "task": "0.5",
        "method": "no-cache",
        "dataset": "gsm8k",
        "gpu_name": gpu_name,
        "gpu_mem_gb": round(gpu_mem_gb, 2),
        "cuda_version": cuda_version,
        "torch_version": torch.__version__,
        "prompt_tokens": prompt_ids.shape[1],
        "gen_length": gen_length,
        "steps": steps,
        "block_length": block_length,
        "elapsed_time_s": round(elapsed_time_s, 3),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "tokens_per_s": round(tokens_per_s, 2),
        "nfe": nfe,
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
