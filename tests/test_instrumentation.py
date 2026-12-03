"""
Referee unit tests for KV cache instrumentation on LLaDA using Fast-dLLM's
native generation functions (`generate`, `generate_with_prefix_cache`,
`generate_with_dual_cache`).

Per program.md:
- test_nocache_zero_deviation: no-cache baseline deviation is exactly 0 at every
  layer and step (running a real full forward pass, with no shortcut).
- test_refresh_every_step_zero_deviation: prefix cache and dual cache, forced to
  refresh every step, give deviation within 1e-3 of 0 and identical tokens to no-cache.
- test_instrumentation_no_side_effect: generated tokens are identical with
  instrumentation on vs off, for every method, on 3 fixed prompts.
"""

from contextlib import contextmanager
import os
import sys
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

from generate import (
    generate,
    generate_with_prefix_cache,
    generate_with_dual_cache,
)
from src.instrumentation import (
    KVDeviationTracker,
    TOKEN_STATUSES,
    compute_deviation_metrics,
)
from src.testing_utils import create_tiny_llada_model


MASK_ID = 499


@contextmanager
def force_refresh_kv_cache(model, tracker: KVDeviationTracker):
    """
    Wraps `model.forward` (entered inside `tracker.instrument_generation`) so that
    every cached forward call (`past_key_values is not None`) refreshes
    `past_key_values` from a fresh full forward pass on the current sequence `x`
    before running the cached forward pass.

    This forces per-step refresh even when `steps_per_block > 1`, while still
    exercising Fast-dLLM's prefix-cache concatenation and dual-cache
    `replace_position` code paths.
    """
    tracked_forward = model.forward
    base_forward = tracker._orig_model_forward
    assert base_forward is not None, "Must be entered inside tracker.instrument_generation"

    last_full_x = None

    def refreshing_forward(*args, **kwargs):
        nonlocal last_full_x

        if tracker._in_true_pass:
            return tracked_forward(*args, **kwargs)

        input_ids = args[0] if len(args) >= 1 else kwargs.get("input_ids")
        past_key_values = kwargs.get("past_key_values", args[4] if len(args) > 4 else None)
        replace_position = kwargs.get("replace_position", args[10] if len(args) > 10 else None)

        if past_key_values is None:
            last_full_x = input_ids.detach().clone()
            return tracked_forward(*args, **kwargs)

        # Reconstruct full sequence x at this step
        if replace_position is None:
            past_len = past_key_values[0][0].shape[-2]
            x_full = torch.cat([last_full_x[:, :past_len], input_ids.detach()], dim=1)
        else:
            replace_idx = replace_position[0].nonzero(as_tuple=True)[0]
            x_full = last_full_x.clone()
            x_full[0, replace_idx] = input_ids[0].detach()
        last_full_x = x_full

        # Recompute fresh past_key_values on x_full with tracker paused
        rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        prev_mode = tracker.mode
        prev_in_true = tracker._in_true_pass
        tracker.mode = None
        tracker._in_true_pass = True
        try:
            with torch.no_grad():
                fresh_out = base_forward(x_full, use_cache=True)
        finally:
            tracker.mode = prev_mode
            tracker._in_true_pass = prev_in_true
            torch.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state)

        fresh_pkv = fresh_out.past_key_values
        if replace_position is None:
            past_len = past_key_values[0][0].shape[-2]
            refreshed_pkv = [
                tuple(kv[:, :, :past_len].clone() for kv in layer_past)
                for layer_past in fresh_pkv
            ]
        else:
            refreshed_pkv = [
                tuple(kv.clone() for kv in layer_past)
                for layer_past in fresh_pkv
            ]

        new_kwargs = dict(kwargs)
        new_kwargs["past_key_values"] = refreshed_pkv
        return tracked_forward(*args, **new_kwargs)

    model.forward = refreshing_forward
    try:
        yield
    finally:
        model.forward = tracked_forward
        last_full_x = None


def _records_by(records, *, step=None, layer=None, token_status=None):
    return [
        r for r in records
        if (step is None or r["step"] == step)
        and (layer is None or r["layer"] == layer)
        and (token_status is None or r["token_status"] == token_status)
    ]


def test_nocache_zero_deviation():
    """
    Referee Test (program.md): when no cache is used, the instrumentation runs
    the real full forward pass at every step (no shortcut) and reports exact 0.0
    deviation across all layers, steps, and token statuses.
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=10
    )
    torch.manual_seed(101)
    prompt = torch.randint(0, 490, (1, 8))

    steps = 4
    gen_length = 8
    block_length = 4

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        x_gen, nfe = generate(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
        )

    assert nfe == steps
    # Confirm a real full forward pass ran for every step (non-circular test)
    assert tracker.true_forward_count == steps
    assert len(tracker.step_metadata) == steps
    assert len(tracker.records) > 0

    for meta in tracker.step_metadata:
        assert meta["used_past_kv"] is False
        assert meta["used_replace_position"] is False
        assert meta["k_shape"] == (1, 2, 16, 32)
        assert meta["v_shape"] == (1, 2, 16, 32)

    recorded_statuses = {r["token_status"] for r in tracker.records}
    assert recorded_statuses == set(TOKEN_STATUSES)

    for record in tracker.records:
        assert record["k_l2_dev"] == 0.0, f"Expected 0.0 k_l2_dev, got {record}"
        assert record["k_cos_dev"] == 0.0, f"Expected 0.0 k_cos_dev, got {record}"
        assert record["k_cos_sim"] == 1.0, f"Expected 1.0 k_cos_sim, got {record}"
        assert record["v_l2_dev"] == 0.0, f"Expected 0.0 v_l2_dev, got {record}"
        assert record["v_cos_dev"] == 0.0, f"Expected 0.0 v_cos_dev, got {record}"
        assert record["v_cos_sim"] == 1.0, f"Expected 1.0 v_cos_sim, got {record}"


def test_prefix_cache_nonzero_deviation_and_alignment():
    """
    Tests Fast-dLLM's native `generate_with_prefix_cache`:
    - Produces nonzero KV deviation on cached steps
    - Keeps K/V shapes aligned to the full sequence at every step
    - Tracks all proposal token statuses (prompt, decoded, masked, masked_in_block, masked_future, all)
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=11
    )
    torch.manual_seed(102)
    prompt = torch.randint(0, 490, (1, 8))

    steps = 4
    gen_length = 8
    block_length = 4
    seq_len = prompt.shape[1] + gen_length

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        x_gen, nfe = generate_with_prefix_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
        )

    assert nfe == steps
    assert tracker.true_forward_count == steps
    assert x_gen.shape == (1, seq_len)
    assert (x_gen[:, prompt.shape[1]:] != MASK_ID).all()

    # Check step metadata: full refresh at steps 0 and 2, cached at steps 1 and 3
    assert [m["used_past_kv"] for m in tracker.step_metadata] == [False, True, False, True]
    assert [m["used_replace_position"] for m in tracker.step_metadata] == [False, False, False, False]
    assert [m["input_len"] for m in tracker.step_metadata] == [16, 8, 16, 4]
    for m in tracker.step_metadata:
        assert m["k_shape"] == (1, 2, seq_len, 32)
        assert m["v_shape"] == (1, 2, seq_len, 32)

    # Refresh steps (0, 2) must have exact 0.0 deviation
    for refresh_step in (0, 2):
        for r in _records_by(tracker.records, step=refresh_step):
            assert r["k_l2_dev"] == 0.0
            assert r["v_l2_dev"] == 0.0

    # Cached step 1 (block 0): prompt is cached -> nonzero deviation in deeper layers (>= 1)
    step1_prompt_l1 = _records_by(tracker.records, step=1, layer=1, token_status="prompt")[0]
    assert step1_prompt_l1["k_l2_dev"] > 0.0
    assert step1_prompt_l1["v_l2_dev"] > 0.0
    assert step1_prompt_l1["k_cos_dev"] > 0.0
    assert step1_prompt_l1["v_cos_dev"] > 0.0

    # Cached step 3 (block 1): previously decoded block 0 is cached -> nonzero deviation on decoded
    step3_decoded_l1 = _records_by(tracker.records, step=3, layer=1, token_status="decoded")[0]
    assert step3_decoded_l1["k_l2_dev"] > 0.0
    assert step3_decoded_l1["v_l2_dev"] > 0.0

    # Layer 2 propagates stale prefix attention even to recomputed masked_in_block tokens
    step1_mib_l2 = _records_by(tracker.records, step=1, layer=2, token_status="masked_in_block")[0]
    assert step1_mib_l2["k_l2_dev"] > 0.0
    assert step1_mib_l2["v_l2_dev"] > 0.0


def test_dual_cache_nonzero_deviation_and_alignment():
    """
    Tests Fast-dLLM's native `generate_with_dual_cache`:
    - Exercises the `replace_position` path with in-place `past_key`/`past_value` writes
    - Keeps K/V shapes aligned to the full sequence at every step
    - Verifies the tracker captures the exact K/V attention used at each step (not pre-update
      stale cache and not aliased to `past_key`/`past_value`)
    - Produces nonzero deviation on cached prompt, decoded, and masked_future tokens
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=12
    )
    torch.manual_seed(103)
    prompt = torch.randint(0, 490, (1, 8))

    steps = 4
    gen_length = 8
    block_length = 4
    seq_len = prompt.shape[1] + gen_length

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        x_gen, nfe = generate_with_dual_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
        )

    assert nfe == steps
    assert tracker.true_forward_count == steps
    assert x_gen.shape == (1, seq_len)
    assert (x_gen[:, prompt.shape[1]:] != MASK_ID).all()

    # Verify replace_position path was executed on cached steps 1 and 3
    assert [m["used_past_kv"] for m in tracker.step_metadata] == [False, True, False, True]
    assert [m["used_replace_position"] for m in tracker.step_metadata] == [False, True, False, True]
    assert [m["input_len"] for m in tracker.step_metadata] == [16, 4, 16, 4]
    assert [(m["block_start"], m["block_end"]) for m in tracker.step_metadata] == [
        (8, 12), (8, 12), (12, 16), (12, 16)
    ]
    for m in tracker.step_metadata:
        assert m["k_shape"] == (1, 2, seq_len, 32)
        assert m["v_shape"] == (1, 2, seq_len, 32)

    # Refresh steps (0, 2) must have exact 0.0 deviation
    for refresh_step in (0, 2):
        for r in _records_by(tracker.records, step=refresh_step):
            assert r["k_l2_dev"] == 0.0
            assert r["v_l2_dev"] == 0.0

    # At layer 0, step 1: dual cache overwrites past_key/past_value in-place for the current
    # block [8, 12) before attention. Because layer 0 inputs depend only on token embeddings,
    # the K/V actually used by layer 0 attention must match full recomputation (~0 deviation).
    step1_l0_all = _records_by(tracker.records, step=1, layer=0, token_status="all")[0]
    assert step1_l0_all["k_l2_dev"] < 1e-6
    assert step1_l0_all["v_l2_dev"] < 1e-6

    # At layer 1, step 1: dual cache reuses BOTH prompt AND masked_future from step 0 ->
    # both must have strictly nonzero deviation.
    step1_prompt_l1 = _records_by(tracker.records, step=1, layer=1, token_status="prompt")[0]
    step1_future_l1 = _records_by(tracker.records, step=1, layer=1, token_status="masked_future")[0]
    assert step1_prompt_l1["k_l2_dev"] > 0.0
    assert step1_prompt_l1["v_l2_dev"] > 0.0
    assert step1_future_l1["k_l2_dev"] > 0.0
    assert step1_future_l1["v_l2_dev"] > 0.0

    # At layer 1, step 3 (block 1): decoded block 0 is cached -> nonzero deviation
    step3_decoded_l1 = _records_by(tracker.records, step=3, layer=1, token_status="decoded")[0]
    assert step3_decoded_l1["k_l2_dev"] > 0.0
    assert step3_decoded_l1["v_l2_dev"] > 0.0


def test_dual_cache_inplace_mutation_does_not_alias_captured_kv():
    """
    Explicitly verifies that when dual cache mutates `past_key` and `past_value`
    in place on a subsequent step, the K/V captured by `KVDeviationTracker` for
    the earlier step is a cloned snapshot that is NOT mutated.
    """
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=13
    )
    torch.manual_seed(104)
    x = torch.full((1, 16), MASK_ID, dtype=torch.long)
    x[:, :8] = torch.randint(0, 490, (1, 8))

    with torch.no_grad():
        out0 = model(x, use_cache=True)
    past_kv = out0.past_key_values

    replace_position = torch.zeros_like(x, dtype=torch.bool)
    replace_position[:, 8:12] = True

    tracker = KVDeviationTracker(model)
    with tracker:
        # Step 1: update block [8:12] with new tokens
        x_step1 = x.clone()
        x_step1[:, 8:10] = torch.tensor([[10, 20]])
        tracker.start_used_pass()
        with torch.no_grad():
            model(
                x_step1[:, 8:12],
                past_key_values=past_kv,
                use_cache=True,
                replace_position=replace_position,
            )
        tracker.end_used_pass()

        captured_k_step1 = {lid: t.clone() for lid, t in tracker.used_k.items()}
        captured_v_step1 = {lid: t.clone() for lid, t in tracker.used_v.items()}

        # Mutate past_kv in place via a second dual-cache step (without clearing tracker.used_*)
        x_step2 = x_step1.clone()
        x_step2[:, 10:12] = torch.tensor([[30, 40]])
        with torch.no_grad():
            model(
                x_step2[:, 8:12],
                past_key_values=past_kv,
                use_cache=True,
                replace_position=replace_position,
            )

        # Captured tensors from step 1 must be untouched by step 2's in-place writes
        for lid in captured_k_step1:
            assert torch.equal(tracker.used_k[lid], captured_k_step1[lid]), (
                f"Layer {lid} used_k was mutated by subsequent in-place past_key write!"
            )
            assert torch.equal(tracker.used_v[lid], captured_v_step1[lid]), (
                f"Layer {lid} used_v was mutated by subsequent in-place past_value write!"
            )
        tracker.clear()


def test_refresh_every_step_zero_deviation():
    """
    Referee Test (program.md): each caching method (Fast-dLLM prefix cache and
    dual cache), forced to refresh every step, gives deviation within 1e-3 of 0
    and produces the exact same tokens as the no-cache baseline.

    Tested in both:
    (a) Fast-dLLM's natural per-step refresh cadence (steps_per_block == 1), and
    (b) Multi-step blocks (steps_per_block == 2) with forced cache refresh before
        every cached forward pass (exercising prefix concatenation & replace_position).
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=14
    )
    torch.manual_seed(105)
    prompt = torch.randint(0, 490, (1, 8))

    # (a) Natural refresh every step: steps_per_block = 1 (gen_length=8, steps=4, block_length=2)
    base_tokens_a, base_nfe_a = generate(
        model, prompt, steps=4, gen_length=8, block_length=2,
        temperature=0.0, remasking="low_confidence", mask_id=MASK_ID,
    )
    for name, gen_fn in [
        ("prefix_cache", generate_with_prefix_cache),
        ("dual_cache", generate_with_dual_cache),
    ]:
        tracker = KVDeviationTracker(model)
        with tracker.instrument_generation(
            prompt_len=prompt.shape[1], block_length=2, mask_id=MASK_ID
        ):
            tokens, nfe = gen_fn(
                model, prompt, steps=4, gen_length=8, block_length=2,
                temperature=0.0, remasking="low_confidence", mask_id=MASK_ID,
            )
        assert nfe == base_nfe_a
        assert tracker.true_forward_count == base_nfe_a
        assert torch.equal(tokens, base_tokens_a), (
            f"{name} (steps_per_block=1) tokens differed from no-cache baseline"
        )
        assert len(tracker.records) > 0
        for r in tracker.records:
            assert r["k_l2_dev"] < 1e-3, f"{name} exceeded 1e-3 k_l2_dev: {r}"
            assert r["k_cos_dev"] < 1e-3, f"{name} exceeded 1e-3 k_cos_dev: {r}"
            assert r["v_l2_dev"] < 1e-3, f"{name} exceeded 1e-3 v_l2_dev: {r}"
            assert r["v_cos_dev"] < 1e-3, f"{name} exceeded 1e-3 v_cos_dev: {r}"

    # (b) Multi-step blocks (gen_length=8, steps=8, block_length=4 -> 4 steps/block,
    # 3 consecutive cached steps per block) with forced refresh on every cached forward pass
    # (exercises prefix concatenation + repeated dual-cache replace_position in-place writes).
    base_tokens_b, base_nfe_b = generate(
        model, prompt, steps=8, gen_length=8, block_length=4,
        temperature=0.0, remasking="low_confidence", mask_id=MASK_ID,
    )
    for name, gen_fn, expect_replace_pos in [
        ("prefix_cache", generate_with_prefix_cache, False),
        ("dual_cache", generate_with_dual_cache, True),
    ]:
        tracker = KVDeviationTracker(model)
        with tracker.instrument_generation(
            prompt_len=prompt.shape[1], block_length=4, mask_id=MASK_ID
        ):
            with force_refresh_kv_cache(model, tracker):
                tokens, nfe = gen_fn(
                    model, prompt, steps=8, gen_length=8, block_length=4,
                    temperature=0.0, remasking="low_confidence", mask_id=MASK_ID,
                )

        assert nfe == base_nfe_b == 8
        assert tracker.true_forward_count == base_nfe_b
        cached_steps = sum(1 for m in tracker.step_metadata if m["used_past_kv"])
        assert cached_steps == 6, f"{name}: expected 6 cached steps, got {cached_steps}"
        replace_pos_steps = sum(1 for m in tracker.step_metadata if m["used_replace_position"])
        assert replace_pos_steps == (6 if expect_replace_pos else 0)
        assert torch.equal(tokens, base_tokens_b), (
            f"{name} (forced refresh every step) tokens differed from no-cache baseline"
        )
        assert len(tracker.records) > 0
        for r in tracker.records:
            assert r["k_l2_dev"] < 1e-3, f"{name} exceeded 1e-3 k_l2_dev: {r}"
            assert r["k_cos_dev"] < 1e-3, f"{name} exceeded 1e-3 k_cos_dev: {r}"
            assert r["v_l2_dev"] < 1e-3, f"{name} exceeded 1e-3 v_l2_dev: {r}"
            assert r["v_cos_dev"] < 1e-3, f"{name} exceeded 1e-3 v_cos_dev: {r}"


def test_instrumentation_no_side_effect():
    """
    Referee Test (program.md): with instrumentation on, generated tokens are
    identical to a run with instrumentation off, for every method (no-cache,
    prefix cache, dual cache), on 3 fixed prompts.
    """
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=20
    )

    prompts = []
    for p_seed in (201, 202, 203):
        torch.manual_seed(p_seed)
        prompts.append(torch.randint(0, 490, (1, 8)))

    methods = [
        ("no_cache", generate),
        ("prefix_cache", generate_with_prefix_cache),
        ("dual_cache", generate_with_dual_cache),
    ]

    for p_idx, prompt in enumerate(prompts):
        for method_name, gen_fn in methods:
            # Deterministic (low_confidence, temperature=0) and stochastic (random remasking)
            for remasking in ("low_confidence", "random"):
                torch.manual_seed(12345 + p_idx)
                tokens_off, nfe_off = gen_fn(
                    model,
                    prompt,
                    steps=4,
                    gen_length=8,
                    block_length=4,
                    temperature=0.0,
                    remasking=remasking,
                    mask_id=MASK_ID,
                )

                tracker = KVDeviationTracker(model)
                torch.manual_seed(12345 + p_idx)
                with tracker.instrument_generation(
                    prompt_len=prompt.shape[1], block_length=4, mask_id=MASK_ID
                ):
                    tokens_on, nfe_on = gen_fn(
                        model,
                        prompt,
                        steps=4,
                        gen_length=8,
                        block_length=4,
                        temperature=0.0,
                        remasking=remasking,
                        mask_id=MASK_ID,
                    )

                assert nfe_on == nfe_off, f"NFE differed for {method_name} ({remasking})"
                assert torch.equal(tokens_off, tokens_on), (
                    f"Generated tokens differed with instrumentation on for "
                    f"{method_name} ({remasking}) on prompt {p_idx}"
                )
                assert len(tracker.records) > 0


def test_memory_rule_no_tensors_retained():
    """
    Verifies that full K and V tensors are immediately discarded after each step,
    leaving tensor storage dicts empty and storing only scalars/tuples in records.
    """
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=30
    )
    torch.manual_seed(301)
    prompt = torch.randint(0, 490, (1, 8))

    for gen_fn in (generate, generate_with_prefix_cache, generate_with_dual_cache):
        tracker = KVDeviationTracker(model)
        with tracker.instrument_generation(
            prompt_len=prompt.shape[1], block_length=4, mask_id=MASK_ID
        ):
            gen_fn(
                model,
                prompt,
                steps=4,
                gen_length=8,
                block_length=4,
                temperature=0.0,
                remasking="low_confidence",
                mask_id=MASK_ID,
            )

        assert len(tracker.used_k) == 0, "used_k dictionary is not empty!"
        assert len(tracker.used_v) == 0, "used_v dictionary is not empty!"
        assert len(tracker.true_k) == 0, "true_k dictionary is not empty!"
        assert len(tracker.true_v) == 0, "true_v dictionary is not empty!"
        assert len(tracker.records) > 0

        for rec in tracker.records:
            for val in rec.values():
                assert not isinstance(val, torch.Tensor), f"Tensor leaked into record: {rec}"
        for meta in tracker.step_metadata:
            for val in meta.values():
                assert not isinstance(val, torch.Tensor), f"Tensor leaked into metadata: {meta}"


def test_token_statuses_match_proposal_and_partition_sequence():
    """
    Verifies token statuses are named (all, prompt, decoded, masked, masked_in_block,
    masked_future), with no legacy status names, and token counts partition the sequence.
    """
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=31
    )
    torch.manual_seed(302)
    prompt = torch.randint(0, 490, (1, 8))

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=4, mask_id=MASK_ID
    ):
        generate_with_dual_cache(
            model,
            prompt,
            steps=4,
            gen_length=8,
            block_length=4,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
        )

    statuses_seen = {r["token_status"] for r in tracker.records}
    assert statuses_seen == set(TOKEN_STATUSES)
    for legacy in ("prefix", "preserved", "remasked"):
        assert legacy not in statuses_seen

    # Check exact token counts at each step (layer 0)
    expected_counts = {
        0: {"all": 16, "prompt": 8, "decoded": 0, "masked": 8, "masked_in_block": 4, "masked_future": 4},
        1: {"all": 16, "prompt": 8, "decoded": 2, "masked": 6, "masked_in_block": 2, "masked_future": 4},
        2: {"all": 16, "prompt": 8, "decoded": 4, "masked": 4, "masked_in_block": 4, "masked_future": 0},
        3: {"all": 16, "prompt": 8, "decoded": 6, "masked": 2, "masked_in_block": 2, "masked_future": 0},
    }
    for step, exp in expected_counts.items():
        step_recs = {
            r["token_status"]: r["num_tokens"]
            for r in _records_by(tracker.records, step=step, layer=0)
        }
        for status, count in exp.items():
            if count == 0:
                assert status not in step_recs, f"Expected empty status {status} omitted at step {step}"
            else:
                assert step_recs[status] == count, (
                    f"Step {step} status {status}: expected {count}, got {step_recs.get(status)}"
                )
        # Partition checks
        assert step_recs.get("prompt", 0) + step_recs.get("decoded", 0) + step_recs.get("masked", 0) == step_recs["all"]
        assert step_recs.get("masked_in_block", 0) + step_recs.get("masked_future", 0) == step_recs.get("masked", 0)


def test_batch_size_one_assertions():
    """
    Verifies batch size 1 is asserted with a clear message in
    `compute_deviation_metrics`, `record_step`, and `instrument_generation`.
    """
    # 1. compute_deviation_metrics with B=2 tensors
    t_b2 = torch.randn(2, 2, 10, 32)
    with pytest.raises(AssertionError, match="batch size 1"):
        compute_deviation_metrics(t_b2, t_b2.clone())

    # 2. compute_deviation_metrics with B=1 tensors but 2D mask of shape (2, 10)
    t_b1 = torch.randn(1, 2, 10, 32)
    mask_b2 = torch.ones(2, 10, dtype=torch.bool)
    with pytest.raises(AssertionError, match="batch size 1"):
        compute_deviation_metrics(t_b1, t_b1.clone(), mask=mask_b2)

    # 3. record_step with B=2 input x
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=40
    )
    tracker = KVDeviationTracker(model)
    x_b2 = torch.randint(0, 490, (2, 12))
    with pytest.raises(AssertionError, match="batch size 1"):
        tracker.record_step(step=0, x=x_b2, prompt_len=8, mask_id=MASK_ID)

    # 4. instrument_generation with B=2 prompt
    prompt_b2 = torch.randint(0, 490, (2, 8))
    with pytest.raises(AssertionError, match="batch size 1"):
        with tracker.instrument_generation(prompt_len=8, block_length=4, mask_id=MASK_ID):
            generate(model, prompt_b2, steps=2, gen_length=4, block_length=4, mask_id=MASK_ID)


def test_compute_deviation_metrics_edge_cases():
    """Test mathematical accuracy of compute_deviation_metrics on synthetic tensors."""
    # 1. Identical tensors -> 0 deviation, 1 cos sim
    t1 = torch.randn(1, 2, 10, 32)
    metrics_id = compute_deviation_metrics(t1, t1.clone())
    assert metrics_id["l2_deviation"] == 0.0
    assert metrics_id["cosine_deviation"] == 0.0
    assert metrics_id["cosine_similarity"] == 1.0
    assert metrics_id["num_tokens"] == 10

    # 2. Opposite tensors -> 2.0 L2 dev, -1.0 cos sim, 2.0 cos dev
    t2 = -t1
    metrics_opp = compute_deviation_metrics(t1, t2)
    assert abs(metrics_opp["l2_deviation"] - 2.0) < 1e-5
    assert abs(metrics_opp["cosine_similarity"] - (-1.0)) < 1e-5
    assert abs(metrics_opp["cosine_deviation"] - 2.0) < 1e-5

    # 3. Empty mask -> None
    empty_mask = torch.zeros(10, dtype=torch.bool)
    metrics_empty = compute_deviation_metrics(t1, t1, mask=empty_mask)
    assert metrics_empty["l2_deviation"] is None
    assert metrics_empty["num_tokens"] == 0

    # 4. 2D mask with batch size 1
    mask_2d = torch.zeros(1, 10, dtype=torch.bool)
    mask_2d[0, :4] = True
    metrics_2d = compute_deviation_metrics(t1, t2, mask=mask_2d)
    assert metrics_2d["num_tokens"] == 4
    assert abs(metrics_2d["cosine_deviation"] - 2.0) < 1e-5
