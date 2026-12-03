"""
Referee unit tests for KV cache instrumentation on LLaDA.

Per program.md:
1. test_zero_deviation_no_cache: when no cache is used, the instrumentation reports 0.0 deviation
   across all layers and steps (both L2 and cosine).
2. test_instrumentation_has_no_side_effects: the generated tokens and logits match identically
   with instrumentation enabled vs disabled (using a fixed seed).
"""

import os
import sys
from typing import Tuple
import pytest
import torch

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

_fast_dllm_path = os.path.abspath(
    os.path.join(_project_root, "third_party", "Fast-dLLM", "v1", "llada")
)
if _fast_dllm_path not in sys.path:
    sys.path.insert(0, _fast_dllm_path)

from generate import get_transfer_index, get_num_transfer_tokens
from src.instrumentation import KVDeviationTracker, compute_deviation_metrics
from src.testing_utils import create_tiny_llada_model


def run_sampling_loop(
    model,
    prompt: torch.Tensor,
    steps: int = 4,
    gen_length: int = 8,
    block_length: int = 8,
    mask_id: int = 499,
    tracker: KVDeviationTracker = None,
    use_prefix_cache: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Standard diffusion LLM sampling loop with optional KV instrumentation.
    Returns (generated_sequence, logits_of_last_step).
    """
    B = prompt.shape[0]
    Lp = prompt.shape[1]
    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long)
    x[:, :Lp] = prompt.clone()

    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks

    last_logits = None

    for num_block in range(num_blocks):
        current_block_start = Lp + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        past_key_values = None

        for i in range(steps_per_block):
            mask_index = (x == mask_id)
            mask_index[:, current_block_end:] = 0

            if tracker is not None:
                tracker.start_used_pass()

            if use_prefix_cache and i > 0 and past_key_values is not None:
                # Semi-cached forward pass (prefix cached)
                out = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True)
                logits = out.logits
            else:
                out = model(x, use_cache=use_prefix_cache)
                logits = out.logits
                if use_prefix_cache and i == 0:
                    # Extract prompt prefix past_key_values
                    past_key_values = []
                    for layer_past in out.past_key_values:
                        past_key_values.append(
                            tuple(kv[:, :, :current_block_start] for kv in layer_past)
                        )

            if tracker is not None:
                tracker.end_used_pass()
                tracker.record_step(
                    step=i,
                    x=x,
                    prompt_len=Lp,
                    mask_id=mask_id,
                    is_no_cache=(not use_prefix_cache or i == 0),
                )

            last_logits = logits.clone()

            # Transfer unmasked tokens
            active_x = x[:, current_block_start:] if (use_prefix_cache and i > 0) else x
            active_mask = (x[:, current_block_start:] == mask_id) if (use_prefix_cache and i > 0) else mask_index
            if use_prefix_cache and i > 0:
                active_mask[:, block_length:] = 0

            x0, transfer_index = get_transfer_index(
                logits,
                temperature=0.0,
                remasking="low_confidence",
                mask_index=active_mask,
                x=active_x,
                num_transfer_tokens=num_transfer_tokens[:, i],
            )

            if use_prefix_cache and i > 0:
                x[:, current_block_start:][transfer_index] = x0[transfer_index]
            else:
                x[transfer_index] = x0[transfer_index]

    return x, last_logits


from typing import Tuple


def test_zero_deviation_no_cache():
    """
    Referee Test 1: When no cache is used, the instrumentation reports 0.0
    deviation across all layers and steps (both L2 and cosine).
    """
    model = create_tiny_llada_model(n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=499, seed=10)
    prompt = torch.randint(0, 490, (1, 8))

    tracker = KVDeviationTracker(model)
    with tracker:
        x_gen, _ = run_sampling_loop(
            model=model,
            prompt=prompt,
            steps=4,
            gen_length=8,
            block_length=8,
            mask_id=499,
            tracker=tracker,
            use_prefix_cache=False,
        )

    # Verify that records were generated across all steps and layers
    assert len(tracker.records) > 0, "No records captured by tracker!"

    for record in tracker.records:
        assert record["k_l2_dev"] == 0.0, f"Expected 0.0 k_l2_dev, got {record['k_l2_dev']} in {record}"
        assert record["k_cos_dev"] == 0.0, f"Expected 0.0 k_cos_dev, got {record['k_cos_dev']} in {record}"
        assert record["k_cos_sim"] == 1.0, f"Expected 1.0 k_cos_sim, got {record['k_cos_sim']} in {record}"
        assert record["v_l2_dev"] == 0.0, f"Expected 0.0 v_l2_dev, got {record['v_l2_dev']} in {record}"
        assert record["v_cos_dev"] == 0.0, f"Expected 0.0 v_cos_dev, got {record['v_cos_dev']} in {record}"
        assert record["v_cos_sim"] == 1.0, f"Expected 1.0 v_cos_sim, got {record['v_cos_sim']} in {record}"


def test_instrumentation_has_no_side_effects():
    """
    Referee Test 2: The generated tokens and logits match identically with
    instrumentation enabled vs disabled (using a fixed seed).
    """
    model = create_tiny_llada_model(n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=499, seed=20)
    prompt = torch.randint(0, 490, (1, 8))

    # Run 1: without instrumentation
    torch.manual_seed(12345)
    tokens_uninstrumented, logits_uninstrumented = run_sampling_loop(
        model=model,
        prompt=prompt,
        steps=4,
        gen_length=8,
        block_length=8,
        mask_id=499,
        tracker=None,
        use_prefix_cache=False,
    )

    # Run 2: with instrumentation
    tracker = KVDeviationTracker(model)
    torch.manual_seed(12345)
    with tracker:
        tokens_instrumented, logits_instrumented = run_sampling_loop(
            model=model,
            prompt=prompt,
            steps=4,
            gen_length=8,
            block_length=8,
            mask_id=499,
            tracker=tracker,
            use_prefix_cache=False,
        )

    assert torch.equal(tokens_uninstrumented, tokens_instrumented), (
        "Generated tokens differed with instrumentation enabled!"
    )
    assert torch.allclose(logits_uninstrumented, logits_instrumented, atol=1e-7), (
        "Logits differed with instrumentation enabled!"
    )


def test_memory_rule_no_tensors_retained():
    """
    Referee Test 3: Verifies that full K and V tensors are immediately discarded
    on the fly, leaving tensor storage dicts empty between steps.
    """
    model = create_tiny_llada_model(n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=499, seed=30)
    prompt = torch.randint(0, 490, (1, 8))

    tracker = KVDeviationTracker(model)
    with tracker:
        run_sampling_loop(
            model=model,
            prompt=prompt,
            steps=2,
            gen_length=4,
            block_length=4,
            mask_id=499,
            tracker=tracker,
            use_prefix_cache=False,
        )

        # After sampling completes, all temporary tensors must be freed
        assert len(tracker.used_k) == 0, "used_k dictionary is not empty!"
        assert len(tracker.used_v) == 0, "used_v dictionary is not empty!"
        assert len(tracker.true_k) == 0, "true_k dictionary is not empty!"
        assert len(tracker.true_v) == 0, "true_v dictionary is not empty!"
        assert len(tracker.records) > 0, "No scalar records saved!"


def test_compute_deviation_metrics_edge_cases():
    """Test mathematical accuracy of compute_deviation_metrics on synthetic tensors."""
    # 1. Identical tensors -> 0 deviation, 1 cos sim
    t1 = torch.randn(1, 2, 10, 32)
    metrics_id = compute_deviation_metrics(t1, t1.clone())
    assert metrics_id["l2_deviation"] == 0.0
    assert metrics_id["cosine_deviation"] == 0.0
    assert metrics_id["cosine_similarity"] == 1.0

    # 2. Opposite tensors -> 2.0 L2 dev, -1.0 cos sim, 2.0 cos dev
    t2 = -t1
    metrics_opp = compute_deviation_metrics(t1, t2)
    assert abs(metrics_opp["cosine_similarity"] - (-1.0)) < 1e-5
    assert abs(metrics_opp["cosine_deviation"] - 2.0) < 1e-5

    # 3. Empty mask -> None
    empty_mask = torch.zeros(10, dtype=torch.bool)
    metrics_empty = compute_deviation_metrics(t1, t1, mask=empty_mask)
    assert metrics_empty["l2_deviation"] is None
    assert metrics_empty["num_tokens"] == 0
