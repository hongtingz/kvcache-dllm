"""No-cache baseline inference for LLaDA-8B-Instruct on GSM8K."""

from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))

from eval.gsm8k import evaluate_predictions
from generate import generate


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_nvidia_smi_gpu_name() -> str:
    """Return GPU name reported by nvidia-smi (falls back to torch device name)."""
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


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    """Format a GSM8K question with the model's zero-shot chat template."""
    chat_prompt = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        chat_prompt, add_generation_prompt=True, tokenize=False
    )


def generate_nocache_single(
    model,
    tokenizer,
    question: str,
    gen_length: int = 256,
    steps: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Generate a single response with LLaDA no-cache decoding."""
    formatted_prompt = format_gsm8k_prompt(tokenizer, question)
    prompt_ids = tokenizer(formatted_prompt, return_tensors="pt")["input_ids"].to(device)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    start_t = time.perf_counter()

    out_ids, nfe = generate(
        model=model,
        prompt=prompt_ids,
        steps=steps,
        gen_length=gen_length,
        block_length=block_length,
        temperature=temperature,
        remasking=remasking,
        mask_id=mask_id,
    )

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - start_t

    gen_ids = out_ids[0, prompt_ids.shape[1] :]
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "generated_text": generated_text,
        "prompt_tokens": int(prompt_ids.shape[1]),
        "gen_tokens": int(len(gen_ids)),
        "nfe": int(nfe),
        "latency_s": elapsed_s,
    }


def run_gsm8k_nocache(
    model,
    tokenizer,
    problem_indices: Sequence[int],
    gen_length: int = 256,
    steps: int = 128,
    block_length: int = 32,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
    seed: int = 0,
    device: str = "cuda",
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run no-cache baseline on selected GSM8K test problems and score with eval/gsm8k.py."""
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    indices = [int(i) for i in problem_indices]

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    predictions: List[str] = []
    references: List[str] = []
    per_problem_meta: List[Dict[str, Any]] = []

    total_gen_tokens = 0
    total_latency_s = 0.0

    for pos, idx in enumerate(indices):
        set_seed(seed)
        sample = dataset[idx]
        question = sample["question"]
        ground_truth = sample["answer"]

        res = generate_nocache_single(
            model=model,
            tokenizer=tokenizer,
            question=question,
            gen_length=gen_length,
            steps=steps,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
            mask_id=mask_id,
            device=device,
        )

        predictions.append(res["generated_text"])
        references.append(ground_truth)
        total_gen_tokens += res["gen_tokens"]
        total_latency_s += res["latency_s"]

        per_problem_meta.append(
            {
                "problem_id": idx,
                "prompt_tokens": res["prompt_tokens"],
                "gen_tokens": res["gen_tokens"],
                "nfe": res["nfe"],
                "latency_s": round(res["latency_s"], 3),
                "question": question,
            }
        )

        if verbose:
            print(
                f"[{pos + 1}/{len(indices)}] problem_id={idx} "
                f"latency={res['latency_s']:.2f}s nfe={res['nfe']}"
            )

    if device.startswith("cuda") and torch.cuda.is_available():
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    else:
        peak_mem_gb = 0.0

    eval_out = evaluate_predictions(predictions, references)
    per_problem: List[Dict[str, Any]] = []
    for meta, detail in zip(per_problem_meta, eval_out["details"]):
        per_problem.append(
            {
                "problem_id": meta["problem_id"],
                "prompt_tokens": meta["prompt_tokens"],
                "gen_tokens": meta["gen_tokens"],
                "nfe": meta["nfe"],
                "latency_s": meta["latency_s"],
                "extracted_pred": detail["extracted_pred"],
                "extracted_gt": detail["extracted_gt"],
                "correct": detail["correct"],
                "prediction_raw": detail["prediction_raw"],
                "reference_raw": detail["reference_raw"],
            }
        )

    n_problems = len(indices)
    mean_latency_s = total_latency_s / n_problems if n_problems > 0 else 0.0
    tokens_per_s = total_gen_tokens / total_latency_s if total_latency_s > 0 else 0.0

    return {
        "method": "no-cache",
        "dataset": "gsm8k",
        "problem_indices": indices,
        "n_problems": n_problems,
        "seed": seed,
        "gen_length": gen_length,
        "steps": steps,
        "block_length": block_length,
        "temperature": temperature,
        "remasking": remasking,
        "mask_id": mask_id,
        "accuracy": round(eval_out["accuracy"], 4),
        "correct": int(eval_out["correct"]),
        "total": int(eval_out["total"]),
        "total_latency_s": round(total_latency_s, 3),
        "latency_s": round(mean_latency_s, 3),
        "tokens_per_s": round(tokens_per_s, 2),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "per_problem": per_problem,
    }
