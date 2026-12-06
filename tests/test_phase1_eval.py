"""
Unit tests for Phase 1 prompt builders, stop-sequence post-processing,
YAML configs, warm-up exclusion, and all four method dispatchers on a tiny CPU model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest
import torch
import yaml

from eval.gsm8k import extract_prediction
from src.evaluator import VALID_METHODS, run_gsm8k_evaluation
from src.methods.fast_dllm import generate_fast_dllm_dual
from src.prompts import (
    DKV_ZERO_SHOT_PREFIX,
    build_gsm8k_messages,
    decode_and_postprocess,
    sample_lm_eval_fewshot_indices,
    select_warmup_train_indices,
    truncate_at_stop_sequences,
)
from src.testing_utils import create_tiny_llada_model

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyTokenizer:
    """Minimal deterministic tokenizer for tiny CPU model tests."""

    def __init__(self, vocab_size: int = 128, mask_id: int = 127):
        self.vocab_size = vocab_size
        self.mask_id = mask_id

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        parts = [f"{m['role']}: {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("assistant:")
        return "\n".join(parts)

    def __call__(self, text: str, return_tensors=None, add_special_tokens=True):
        # Map characters into [1, vocab_size - 2] so mask_id is never produced in prompts
        ids = [(ord(ch) % (self.vocab_size - 2)) + 1 for ch in text[:12]]
        if not ids:
            ids = [1]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids) + " #### 42"


def test_phase1_yaml_configs_are_valid():
    expected = {
        "phase1_nocache.yaml": ("1.1", "no-cache", "llada_4shot_opencompass", 77.5),
        "phase1_dkv.yaml": ("1.2", "dkv-cache", "dkv_zero_shot", 78.85),
        "phase1_fast_prefix.yaml": ("1.3", "fast-dllm-prefix", "lm_eval_5shot", 79.5),
        "phase1_fast_dual.yaml": ("1.4", "fast-dllm-dual", "lm_eval_8shot", 76.9),
    }
    for fname, (task, method, prompt_style, pub_acc) in expected.items():
        path = REPO_ROOT / "configs" / fname
        assert path.exists(), f"Missing config {path}"
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assert cfg["task"] == task
        assert cfg["method"] == method
        assert cfg["prompt_style"] == prompt_style
        assert cfg["gen_length"] == 256
        assert cfg["steps"] == 256
        assert cfg["block_length"] == 32
        assert cfg["warmup_problems"] == 2
        assert cfg["published_accuracy"] == pub_acc
        assert cfg["published_paper"]
        assert cfg["published_table"]


def test_shared_yaml_locked_and_matches_team_settings():
    path = REPO_ROOT / "configs" / "shared.yaml"
    assert path.exists(), f"Missing locked shared config {path}"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["status"] == "LOCKED"
    assert cfg["locked"] is True
    assert cfg["dataset"] == "gsm8k"
    assert cfg["split"] == "comparison"
    assert cfg["n_problems"] == 200
    assert cfg["prompt_style"] == "llada_4shot_opencompass"
    assert cfg["gen_length"] == 256
    assert cfg["block_length"] == 32
    assert cfg["steps"] == 256
    assert cfg["threshold"] is None
    assert cfg["factor"] is None
    assert cfg["remasking"] == "low_confidence"
    assert cfg["temperature"] == 0.0
    assert cfg["cache_reloading_step"] == 8
    assert cfg["warmup_problems"] == 2
    assert cfg["seed"] == 0
    assert set(cfg["methods"]) == set(VALID_METHODS)


def test_prompt_builders_all_styles():
    q = "What is 2 + 2?"
    fake_train = [{"question": f"Q{i}", "answer": f"Work #### {i}"} for i in range(10)]

    m_zero = build_gsm8k_messages(q, "zero_shot")
    assert len(m_zero) == 1 and m_zero[0]["content"] == q

    m_oc = build_gsm8k_messages(q, "llada_4shot_opencompass")
    assert len(m_oc) == 9  # 4 user/assistant pairs + 1 test user turn
    assert [m["role"] for m in m_oc] == [
        "user", "assistant", "user", "assistant",
        "user", "assistant", "user", "assistant", "user",
    ]
    assert q in m_oc[-1]["content"]
    assert "Let's think step by step" in m_oc[-1]["content"]

    m_dkv = build_gsm8k_messages(q, "dkv_zero_shot")
    assert len(m_dkv) == 1
    assert m_dkv[0]["content"] == DKV_ZERO_SHOT_PREFIX + q

    m_5 = build_gsm8k_messages(q, "lm_eval_5shot", fewshot_examples=fake_train[:5])
    assert len(m_5) == 1
    assert m_5[0]["content"].count("Question:") == 6
    assert m_5[0]["content"].endswith(f"Question: {q}\nAnswer:")

    m_8 = build_gsm8k_messages(q, "lm_eval_8shot", fewshot_examples=fake_train[:8])
    assert len(m_8) == 1
    assert m_8[0]["content"].count("Question:") == 9


def test_stop_sequence_truncation_prevents_hallucinated_followup():
    hallucinated = (
        "Step 1: 2+2=4.\n#### 4\n\n"
        "Question: Another fake problem?\nAnswer: 99\n#### 99"
    )
    # Without truncation, eval/gsm8k.py extracts the last #### (99)
    assert extract_prediction(hallucinated) == "99"
    # With truncation at "Question:", eval/gsm8k.py extracts the real answer (4)
    truncated = truncate_at_stop_sequences(hallucinated, ("Question:", "</s>"))
    assert extract_prediction(truncated) == "4"


def test_warmup_indices_disjoint_from_fewshot():
    fs = sample_lm_eval_fewshot_indices(n_train=100, num_fewshot=8, seed=1234)
    wu = select_warmup_train_indices(n_train=100, n_warmup=2, exclude_indices=fs)
    assert len(wu) == 2
    assert set(wu).isdisjoint(set(fs))


def test_dual_cache_rejects_undersized_steps_with_threshold():
    model = create_tiny_llada_model(vocab_size=128, n_layers=2, n_heads=2, d_model=32, mask_id=127)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with pytest.raises(ValueError, match="steps // num_blocks >= block_length"):
        generate_fast_dllm_dual(
            model=model,
            prompt=prompt,
            steps=8,
            gen_length=256,
            block_length=32,
            threshold=0.9,
            mask_id=127,
        )


@pytest.mark.parametrize(
    "method,prompt_style,threshold",
    [
        ("no-cache", "llada_4shot_opencompass", None),
        ("dkv-cache", "dkv_zero_shot", None),
        ("fast-dllm-prefix", "lm_eval_5shot", None),
        ("fast-dllm-dual", "lm_eval_8shot", 0.9),
        ("fast-dllm-dual", "llada_4shot_opencompass", None),
    ],
)
def test_run_gsm8k_evaluation_warmup_excluded_all_methods(method, prompt_style, threshold):
    model = create_tiny_llada_model(vocab_size=128, n_layers=2, n_heads=2, d_model=32, mask_id=127)
    tokenizer = _DummyTokenizer(vocab_size=128, mask_id=127)
    fake_train = [{"question": f"Train Q{i}", "answer": f"#### {i}"} for i in range(20)]
    fake_test = [{"question": f"Test Q{i}", "answer": "#### 42"} for i in range(5)]

    res = run_gsm8k_evaluation(
        model=model,
        tokenizer=tokenizer,
        method=method,
        prompt_style=prompt_style,
        problem_indices=[0, 1, 2],
        gen_length=8,
        steps=8,
        block_length=4,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=127,
        seed=0,
        warmup_problems=2,
        cache_reloading_step=2,
        threshold=threshold,
        device="cpu",
        dataset_test=fake_test,
        dataset_train=fake_train,
    )

    assert res["method"] == method
    assert res["warmup_problems"] == 2
    assert len(res["warmup_train_indices"]) == 2
    assert set(res["warmup_train_indices"]).isdisjoint(set(res["fewshot_indices"]))
    assert res["warmup_latency_s"] >= 0.0
    assert res["n_problems"] == 3
    assert res["total"] == 3
    assert len(res["per_problem"]) == 3
    assert [r["problem_id"] for r in res["per_problem"]] == [0, 1, 2]
    assert res["avg_nfe"] > 0
    assert res["tokens_per_s"] > 0
    # Warm-up latency must not be folded into total_latency_s
    sum_per_prob = sum(r["latency_s"] for r in res["per_problem"])
    assert abs(res["total_latency_s"] - sum_per_prob) < 0.05
