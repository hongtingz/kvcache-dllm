"""
Referee test for the no-cache baseline on the GSM8K smoke set (first 20 problems, fixed seed).

Checks that no-cache accuracy matches tests/smoke_reference.json.
Skipped automatically when no CUDA GPU is available.
"""

import json
from pathlib import Path

import pytest
import torch

from src.methods.no_cache import run_gsm8k_nocache
from src.model_utils import load_llada_model_and_tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_REFERENCE_PATH = REPO_ROOT / "tests" / "smoke_reference.json"


def _load_smoke_reference() -> dict:
    assert SMOKE_REFERENCE_PATH.exists(), (
        f"Missing smoke reference file: {SMOKE_REFERENCE_PATH}"
    )
    with open(SMOKE_REFERENCE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_smoke_reference_schema():
    """Verify tests/smoke_reference.json exists and contains consistent metadata."""
    ref = _load_smoke_reference()
    assert ref["method"] == "no-cache"
    assert ref["dataset"] == "gsm8k"
    assert ref["n_problems"] == 20
    assert ref["problem_indices"] == list(range(20))
    assert ref["total"] == 20
    assert len(ref["per_problem"]) == 20
    assert sum(1 for item in ref["per_problem"] if item["correct"]) == ref["correct"]
    expected_acc = (ref["correct"] / ref["total"]) * 100.0
    assert abs(ref["accuracy"] - expected_acc) < 1e-6


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required to run LLaDA-8B-Instruct GSM8K smoke baseline",
)
def test_smoke_baseline():
    """Referee check: no-cache accuracy on the GSM8K smoke set matches tests/smoke_reference.json."""
    ref = _load_smoke_reference()

    model, tokenizer = load_llada_model_and_tokenizer(
        model_id=ref["model_id"],
        device="cuda",
        torch_dtype=torch.bfloat16,
    )

    result = run_gsm8k_nocache(
        model=model,
        tokenizer=tokenizer,
        problem_indices=ref["problem_indices"],
        gen_length=ref["gen_length"],
        steps=ref["steps"],
        block_length=ref["block_length"],
        temperature=ref["temperature"],
        remasking=ref["remasking"],
        mask_id=ref["mask_id"],
        seed=ref["seed"],
        device="cuda",
    )

    assert result["total"] == ref["total"]
    assert result["correct"] == ref["correct"], (
        f"Smoke baseline correct count drifted: got {result['correct']}/{result['total']} "
        f"({result['accuracy']:.2f}%), expected {ref['correct']}/{ref['total']} "
        f"({ref['accuracy']:.2f}%) from run_id={ref['run_id']}"
    )
    assert abs(result["accuracy"] - ref["accuracy"]) < 1e-6, (
        f"Smoke baseline accuracy drifted: got {result['accuracy']:.4f}%, "
        f"expected {ref['accuracy']:.4f}% from run_id={ref['run_id']}"
    )
