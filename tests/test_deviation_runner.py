"""Unit tests for vectorized instrumentation metrics and scripts/run_deviation.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.io_utils import load_deviation_records, load_per_problem_outcomes
from scripts.run_deviation import run_gsm8k_deviation
from src.instrumentation import _compute_metrics_all_masks, compute_deviation_metrics
from src.testing_utils import create_tiny_llada_model
from tests.test_phase1_eval import _DummyTokenizer


def test_vectorized_metrics_match_reference_exact_and_partial():
    torch.manual_seed(42)
    true = torch.randn(1, 4, 16, 8)
    used = true.clone()
    # Perturb only positions 4..11; keep 0..3 and 12..15 bit-identical
    used[:, :, 4:12, :] += 0.25 * torch.randn(1, 4, 8, 8)

    masks = {
        "all": torch.ones(16, dtype=torch.bool),
        "exact_prefix": torch.tensor([True] * 4 + [False] * 12),
        "perturbed_mid": torch.tensor([False] * 4 + [True] * 8 + [False] * 4),
        "exact_suffix": torch.tensor([False] * 12 + [True] * 4),
    }
    active = [
        (name, m.nonzero(as_tuple=True)[0].cpu().numpy(), int(m.sum().item()))
        for name, m in masks.items()
    ]
    vec = _compute_metrics_all_masks(used, true, active)

    for name, m in masks.items():
        ref = compute_deviation_metrics(used, true, m)
        got = vec[name]
        assert got["num_tokens"] == ref["num_tokens"]
        assert abs(got["l2_deviation"] - ref["l2_deviation"]) < 1e-6
        assert abs(got["cosine_similarity"] - ref["cosine_similarity"]) < 1e-6
        assert abs(got["cosine_deviation"] - ref["cosine_deviation"]) < 1e-6

    assert vec["exact_prefix"]["l2_deviation"] == 0.0
    assert vec["exact_prefix"]["cosine_deviation"] == 0.0
    assert vec["exact_suffix"]["l2_deviation"] == 0.0
    assert vec["perturbed_mid"]["l2_deviation"] > 0.0


@pytest.mark.parametrize(
    "method",
    ["no-cache", "dkv-cache", "fast-dllm-prefix", "fast-dllm-dual"],
)
def test_run_gsm8k_deviation_end_to_end_tiny_cpu(tmp_path: Path, method: str):
    model = create_tiny_llada_model(vocab_size=128, n_layers=2, n_heads=2, d_model=32, mask_id=127)
    tokenizer = _DummyTokenizer(vocab_size=128, mask_id=127)
    fake_train = [{"question": f"Train Q{i}", "answer": f"#### {i}"} for i in range(10)]
    fake_test = [{"question": f"Test Q{i}", "answer": "#### 42"} for i in range(5)]

    out_dir = tmp_path / f"dev_{method}"
    res = run_gsm8k_deviation(
        model=model,
        tokenizer=tokenizer,
        method=method,
        prompt_style="llada_4shot_opencompass",
        problem_indices=[1, 3],
        out_dir=out_dir,
        gen_length=8,
        steps=8,
        block_length=4,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=127,
        seed=0,
        warmup_problems=2,
        cache_reloading_step=2,
        threshold=None,
        device="cpu",
        dataset_test=fake_test,
        dataset_train=fake_train,
    )

    assert res["n_problems"] == 2
    assert res["warmup_problems"] == 2
    assert res["total_true_forwards"] == 16  # 2 problems x 8 steps

    # Write predictions.jsonl as main() does and verify analysis/io_utils loaders work
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in res["per_problem"]:
            f.write(json.dumps(row) + "\n")

    dev_df = load_deviation_records(out_dir)
    assert not dev_df.empty
    assert sorted(dev_df["problem_id"].unique().tolist()) == [1, 3]
    assert sorted(dev_df["layer"].unique().tolist()) == [0, 1]
    assert sorted(dev_df["step"].unique().tolist()) == list(range(8))

    if method == "no-cache":
        assert float(dev_df["k_l2_dev"].max()) == 0.0
        assert float(dev_df["v_l2_dev"].max()) == 0.0
    else:
        assert float(dev_df["k_l2_dev"].max()) > 0.0
        assert float(dev_df["v_l2_dev"].max()) > 0.0

    outcomes_df, is_synth = load_per_problem_outcomes(out_dir)
    assert not is_synth
    assert sorted(outcomes_df["problem_id"].tolist()) == [1, 3]
