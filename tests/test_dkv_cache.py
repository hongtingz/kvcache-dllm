"""
Unit tests for ported dKV-Cache-Decode (`src/methods/dkv_cache.py`) running on
Fast-dLLM's `modeling_llada.py` and instrumented with `KVDeviationTracker`.

Tests verify:
1. Refresh-every-step (`cache_reloading_step=1`, `enable_cache=False`, and forced
   per-step KV refresh through the cached non-contiguous `replace_position` path)
   produces KV deviation < 1e-3 and identical tokens to no-cache.
2. Normal caching (default `cache_reloading_step=8` and periodic reload
   `cache_reloading_step=3`) produces nonzero KV deviation on cached steps,
   exact 0.0 deviation on full/reload steps, full-sequence aligned K/V tensors
   (including near-zero layer-0 deviation proving positional alignment), and the
   exact 1-step-delayed active token counts.
3. Instrumentation has zero side effects on generated tokens across 3 fixed
   prompts and restores all monkey-patched rotary hooks cleanly.
4. Direct equivalence against `third_party/dKV-Cache`'s reference
   `modeling_llada_dkv_cache_decode.py` + `llada_dkv_cache_decode.py` on shared
   tiny-model weights.
"""

import importlib.util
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

from generate import generate as fast_dllm_generate
from src.instrumentation import KVDeviationTracker, TOKEN_STATUSES
from src.methods.dkv_cache import (
    DEFAULT_CACHE_RELOADING_STEP,
    generate_with_dkv_cache,
)
from src.testing_utils import create_tiny_llada_model
from tests.test_instrumentation import force_refresh_kv_cache


MASK_ID = 499


def _records_by(records, *, step=None, layer=None, token_status=None):
    return [
        r
        for r in records
        if (step is None or r["step"] == step)
        and (layer is None or r["layer"] == layer)
        and (token_status is None or r["token_status"] == token_status)
    ]


def test_dkv_cache_default_hyperparameters():
    """Verify default hyperparameters match dKV-Cache's LLaDA README/paper default."""
    assert DEFAULT_CACHE_RELOADING_STEP == 8


def test_dkv_cache_refresh_every_step_zero_deviation():
    """
    Refresh-every-step gives KV deviation < 1e-3 and identical tokens to no-cache:
    (a) Natural per-step refresh via dKV-Cache's `cache_reloading_step=1`
    (b) Caching disabled via `enable_cache=False`
    (c) Multi-step caching (`cache_reloading_step=8`) with forced fresh KV
        before every cached step, exercising the full non-contiguous
        `replace_position` + custom RoPE + scatter path.
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=50
    )
    torch.manual_seed(501)
    prompt = torch.randint(0, 490, (1, 8))

    steps = 8
    gen_length = 8
    block_length = 4

    base_tokens, base_nfe = fast_dllm_generate(
        model,
        prompt,
        steps=steps,
        gen_length=gen_length,
        block_length=block_length,
        temperature=0.0,
        remasking="low_confidence",
        mask_id=MASK_ID,
    )

    # (a) Natural refresh every step: cache_reloading_step=1
    tracker_a = KVDeviationTracker(model)
    with tracker_a.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        tokens_a, nfe_a = generate_with_dkv_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=True,
            cache_reloading_step=1,
        )

    assert nfe_a == base_nfe == steps
    assert tracker_a.true_forward_count == steps
    assert torch.equal(tokens_a, base_tokens), (
        "dKV-Cache (cache_reloading_step=1) tokens differed from no-cache baseline"
    )
    assert len(tracker_a.records) > 0
    for r in tracker_a.records:
        assert r["k_l2_dev"] < 1e-3, f"Exceeded 1e-3 k_l2_dev: {r}"
        assert r["k_cos_dev"] < 1e-3, f"Exceeded 1e-3 k_cos_dev: {r}"
        assert r["v_l2_dev"] < 1e-3, f"Exceeded 1e-3 v_l2_dev: {r}"
        assert r["v_cos_dev"] < 1e-3, f"Exceeded 1e-3 v_cos_dev: {r}"

    # (b) Caching disabled: enable_cache=False
    tracker_b = KVDeviationTracker(model)
    with tracker_b.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        tokens_b, nfe_b = generate_with_dkv_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=False,
        )

    assert nfe_b == base_nfe == steps
    assert torch.equal(tokens_b, base_tokens)
    for r in tracker_b.records:
        assert r["k_l2_dev"] == 0.0
        assert r["v_l2_dev"] == 0.0

    # (c) Multi-step caching (cache_reloading_step=8) forced to refresh every step
    #     through the actual non-contiguous replace_position + custom RoPE path
    tracker_c = KVDeviationTracker(model)
    with tracker_c.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        with force_refresh_kv_cache(model, tracker_c):
            tokens_c, nfe_c = generate_with_dkv_cache(
                model,
                prompt,
                steps=steps,
                gen_length=gen_length,
                block_length=block_length,
                temperature=0.0,
                remasking="low_confidence",
                mask_id=MASK_ID,
                enable_cache=True,
                cache_reloading_step=8,
            )

    assert nfe_c == base_nfe == steps
    assert tracker_c.true_forward_count == steps
    # Steps 2, 3 (block 0) and 6, 7 (block 1) must have executed the cached path
    cached_steps = [m["step"] for m in tracker_c.step_metadata if m["used_past_kv"]]
    assert cached_steps == [2, 3, 6, 7], f"Unexpected cached steps: {cached_steps}"
    assert all(
        m["used_replace_position"]
        for m in tracker_c.step_metadata
        if m["used_past_kv"]
    )
    assert torch.equal(tokens_c, base_tokens), (
        "dKV-Cache (forced refresh on cached path) tokens differed from no-cache baseline"
    )
    for r in tracker_c.records:
        assert r["k_l2_dev"] < 1e-3, f"Forced refresh exceeded 1e-3 k_l2_dev: {r}"
        assert r["k_cos_dev"] < 1e-3, f"Forced refresh exceeded 1e-3 k_cos_dev: {r}"
        assert r["v_l2_dev"] < 1e-3, f"Forced refresh exceeded 1e-3 v_l2_dev: {r}"
        assert r["v_cos_dev"] < 1e-3, f"Forced refresh exceeded 1e-3 v_cos_dev: {r}"


def test_dkv_cache_normal_caching_nonzero_deviation_and_alignment():
    """
    Normal dKV-Cache-Decode (`enable_cache=True`, default `cache_reloading_step=8`):
    - Produces strictly nonzero KV deviation on cached steps in deeper layers
    - Keeps K/V aligned to the full sequence `(1, H, T, D)` at every step
      (verified both by tensor shapes and by near-zero layer-0 deviation)
    - Follows the exact 1-step-delayed active token count schedule
    - Records all proposal token statuses
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=51
    )
    torch.manual_seed(502)
    prompt = torch.randint(0, 490, (1, 8))

    steps = 8
    gen_length = 8
    block_length = 4
    seq_len = prompt.shape[1] + gen_length

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        x_gen, nfe = generate_with_dkv_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=True,
            cache_reloading_step=DEFAULT_CACHE_RELOADING_STEP,
        )

    assert nfe == steps
    assert tracker.true_forward_count == steps
    assert x_gen.shape == (1, seq_len)
    assert (x_gen[:, prompt.shape[1] :] != MASK_ID).all()

    # Steps 0, 1 (block 0) and 4, 5 (block 1) are full passes;
    # steps 2, 3 (block 0) and 6, 7 (block 1) are cached passes.
    assert [m["used_past_kv"] for m in tracker.step_metadata] == [
        False, False, True, True, False, False, True, True
    ]
    assert [m["used_replace_position"] for m in tracker.step_metadata] == [
        False, False, True, True, False, False, True, True
    ]
    # Exact 1-step-delayed active input lengths (1 token unmasked per step):
    # Block 0: step 0 full (16), step 1 full (16),
    #   step 2 caches prompt(8)+step0(1)=9 -> active 7 (includes step1 token!),
    #   step 3 caches prompt(8)+step0(1)+step1(1)=10 -> active 6 (includes step2 token!).
    # Block 1: step 4 full (16), step 5 full (16),
    #   step 6 caches prompt(8)+blk0(4)+step4(1)=13 -> active 3 (includes step5 token!),
    #   step 7 caches prompt(8)+blk0(4)+step4(1)+step5(1)=14 -> active 2 (includes step6 token!).
    assert [m["input_len"] for m in tracker.step_metadata] == [16, 16, 7, 6, 16, 16, 3, 2]
    assert [(m["block_start"], m["block_end"]) for m in tracker.step_metadata] == [
        (8, 12), (8, 12), (8, 12), (8, 12),
        (12, 16), (12, 16), (12, 16), (12, 16),
    ]

    # Full-sequence alignment of captured K/V at EVERY step
    for m in tracker.step_metadata:
        assert m["k_shape"] == (1, 2, seq_len, 32)
        assert m["v_shape"] == (1, 2, seq_len, 32)

    recorded_statuses = {r["token_status"] for r in tracker.records}
    assert recorded_statuses == set(TOKEN_STATUSES)

    # Full / cache-init steps must have exact 0.0 deviation
    for full_step in (0, 1, 4, 5):
        for r in _records_by(tracker.records, step=full_step):
            assert r["k_l2_dev"] == 0.0
            assert r["v_l2_dev"] == 0.0

    # Layer 0 on cached steps depends only on token embeddings; full-sequence
    # positional alignment guarantees near-zero layer-0 K/V deviation!
    for cached_step in (2, 3, 6, 7):
        l0_all = _records_by(
            tracker.records, step=cached_step, layer=0, token_status="all"
        )[0]
        assert l0_all["k_l2_dev"] < 1e-6, (
            f"Layer 0 K misalignment at step {cached_step}: {l0_all}"
        )
        assert l0_all["v_l2_dev"] < 1e-6, (
            f"Layer 0 V misalignment at step {cached_step}: {l0_all}"
        )

    # Deeper layers (layer >= 1) on cached steps must show strictly nonzero
    # deviation on cached prompt and decoded tokens as well as overall ('all')
    for cached_step in (2, 3, 6, 7):
        prompt_l1 = _records_by(
            tracker.records, step=cached_step, layer=1, token_status="prompt"
        )[0]
        decoded_l1 = _records_by(
            tracker.records, step=cached_step, layer=1, token_status="decoded"
        )[0]
        all_l2 = _records_by(
            tracker.records, step=cached_step, layer=2, token_status="all"
        )[0]
        assert prompt_l1["k_l2_dev"] > 0.0
        assert prompt_l1["v_l2_dev"] > 0.0
        assert prompt_l1["k_cos_dev"] > 0.0
        assert prompt_l1["v_cos_dev"] > 0.0
        assert decoded_l1["k_l2_dev"] > 0.0
        assert decoded_l1["v_l2_dev"] > 0.0
        assert all_l2["k_l2_dev"] > 0.0
        assert all_l2["v_l2_dev"] > 0.0


def test_dkv_cache_periodic_reloading():
    """
    Verify periodic cache reloading (`i % cache_reloading_step == 0`) resets
    KV deviation to exact 0.0 mid-block and resumes caching on subsequent steps.
    """
    model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=52
    )
    torch.manual_seed(503)
    prompt = torch.randint(0, 490, (1, 6))

    steps = 6
    gen_length = 6
    block_length = 6

    tracker = KVDeviationTracker(model)
    with tracker.instrument_generation(
        prompt_len=prompt.shape[1], block_length=block_length, mask_id=MASK_ID
    ):
        x_gen, nfe = generate_with_dkv_cache(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=True,
            cache_reloading_step=3,
        )

    assert nfe == 6
    assert (x_gen[:, prompt.shape[1] :] != MASK_ID).all()

    # With cache_reloading_step=3 over i=0..5:
    # i=0: full, i=1: full (init), i=2: cached, i=3: full (reload!), i=4: cached, i=5: cached
    assert [m["used_past_kv"] for m in tracker.step_metadata] == [
        False, False, True, False, True, True
    ]
    assert [m["input_len"] for m in tracker.step_metadata] == [12, 12, 5, 12, 3, 2]

    # Reload step 3 must reset deviation to exact 0.0
    for r in _records_by(tracker.records, step=3):
        assert r["k_l2_dev"] == 0.0
        assert r["v_l2_dev"] == 0.0

    # Cached steps 2, 4, 5 must have nonzero deviation at layer 1
    for cached_step in (2, 4, 5):
        all_l1 = _records_by(
            tracker.records, step=cached_step, layer=1, token_status="all"
        )[0]
        assert all_l1["k_l2_dev"] > 0.0
        assert all_l1["v_l2_dev"] > 0.0


def test_dkv_cache_instrumentation_no_side_effect_and_hook_cleanup():
    """
    Referee Test (program.md): generated tokens with instrumentation on are
    identical to instrumentation off on 3 fixed prompts, and rotary hooks are
    restored cleanly after generation.
    """
    model = create_tiny_llada_model(
        n_layers=2, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=53
    )
    orig_rotary_forwards = [
        b.rotary_emb.forward for b in model.model.transformer.blocks
    ]

    prompts = []
    for p_seed in (511, 512, 513):
        torch.manual_seed(p_seed)
        prompts.append(torch.randint(0, 490, (1, 8)))

    for p_idx, prompt in enumerate(prompts):
        for remasking in ("low_confidence", "random"):
            torch.manual_seed(777 + p_idx)
            tokens_off, nfe_off = generate_with_dkv_cache(
                model,
                prompt,
                steps=8,
                gen_length=8,
                block_length=4,
                temperature=0.0,
                remasking=remasking,
                mask_id=MASK_ID,
                enable_cache=True,
                cache_reloading_step=8,
            )

            tracker = KVDeviationTracker(model)
            torch.manual_seed(777 + p_idx)
            with tracker.instrument_generation(
                prompt_len=prompt.shape[1], block_length=4, mask_id=MASK_ID
            ):
                tokens_on, nfe_on = generate_with_dkv_cache(
                    model,
                    prompt,
                    steps=8,
                    gen_length=8,
                    block_length=4,
                    temperature=0.0,
                    remasking=remasking,
                    mask_id=MASK_ID,
                    enable_cache=True,
                    cache_reloading_step=8,
                )

            assert nfe_on == nfe_off == 8
            assert torch.equal(tokens_off, tokens_on), (
                f"Tokens differed with instrumentation on ({remasking}, prompt {p_idx})"
            )
            assert len(tracker.used_k) == 0
            assert len(tracker.true_k) == 0
            assert len(tracker.records) > 0

    # Verify rotary_emb.forward was restored to original bound methods
    after_rotary_forwards = [
        b.rotary_emb.forward for b in model.model.transformer.blocks
    ]
    for orig_fn, after_fn in zip(orig_rotary_forwards, after_rotary_forwards):
        assert orig_fn == after_fn


def test_dkv_cache_matches_third_party_reference():
    """
    Direct equivalence check against `third_party/dKV-Cache`'s own
    `modeling_llada_dkv_cache_decode.py` + `llada_dkv_cache_decode.py` on
    identical tiny-model weights, across both `cache_reloading_step=8` and
    `cache_reloading_step=3`.
    """
    dkv_repo = os.path.join(_project_root, "third_party", "dKV-Cache")
    if not os.path.isdir(dkv_repo):
        pytest.skip("third_party/dKV-Cache not present")

    def _load_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Temporarily add third_party/dKV-Cache to sys.path so its internal
    # `from models.configuration_llada import ...` resolves cleanly, then clean up.
    sys.path.insert(0, dkv_repo)
    saved_modules = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k == "models" or k.startswith("models.")
    }
    for k in list(saved_modules):
        del sys.modules[k]
    try:
        cfg_mod = _load_module(
            "models.configuration_llada",
            os.path.join(dkv_repo, "models", "configuration_llada.py"),
        )
        ref_model_mod = _load_module(
            "models.modeling_llada_dkv_cache_decode",
            os.path.join(dkv_repo, "models", "modeling_llada_dkv_cache_decode.py"),
        )
        ref_gen_mod = _load_module(
            "_dkv_ref_llada_dkv_cache_decode",
            os.path.join(dkv_repo, "generation_utils", "llada_dkv_cache_decode.py"),
        )
    finally:
        sys.path.remove(dkv_repo)
        for k in list(sys.modules):
            if k == "models" or k.startswith("models."):
                del sys.modules[k]
        sys.modules.update(saved_modules)

    fast_model = create_tiny_llada_model(
        n_layers=3, d_model=64, n_heads=2, vocab_size=500, mask_id=MASK_ID, seed=60
    )

    ref_config = cfg_mod.LLaDAConfig(**fast_model.config.to_dict())
    ref_model = ref_model_mod.LLaDAModelLM(ref_config, init_params=True)
    ref_model.load_state_dict(fast_model.state_dict(), strict=True)
    ref_model.eval()

    # Apply the same MASK_ID logit penalty that `create_tiny_llada_model` applies to `fast_model`
    orig_ref_forward = ref_model.forward

    def penalized_ref_forward(*args, **kwargs):
        outputs = orig_ref_forward(*args, **kwargs)
        if hasattr(outputs, "logits") and outputs.logits is not None:
            outputs.logits[:, :, MASK_ID] = -float("inf")
        return outputs

    ref_model.forward = penalized_ref_forward

    torch.manual_seed(601)
    prompt = torch.randint(0, 490, (1, 8))

    for steps, gen_length, block_length, reload_step in (
        (8, 8, 4, 8),
        (12, 12, 6, 3),
    ):
        port_tokens, port_nfe = generate_with_dkv_cache(
            fast_model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=True,
            cache_reloading_step=reload_step,
        )
        ref_tokens = ref_gen_mod.generate(
            ref_model,
            None,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=0.0,
            cfg_scale=0.0,
            remasking="low_confidence",
            mask_id=MASK_ID,
            enable_cache=True,
            cache_reloading_step=reload_step,
        )
        assert port_nfe == steps
        assert torch.equal(port_tokens, ref_tokens), (
            f"Ported dKV-Cache tokens differed from third_party/dKV-Cache "
            f"reference for steps={steps}, block_length={block_length}, "
            f"cache_reloading_step={reload_step}!"
        )
