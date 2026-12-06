# Deviations from Published Results

This file records any observed gaps or deviations between our reproduced results and published paper values, along with documented reasons.

| Run ID | Task | Method | Metric | Published | Observed | Difference | Reason / Explanation |
|--------|------|--------|--------|-----------|----------|------------|----------------------|

## Implementation Adaptations (Porting Methods onto Fast-dLLM `modeling_llada.py`)

### dKV-Cache-Decode (`src/methods/dkv_cache.py`, ported from `third_party/dKV-Cache` commit `49a76fcc43b744ec2d960137f216e419317138b1`)
1. **Sequence-aligned KV cache via Fast-dLLM `replace_position` + custom RoPE wrapper instead of custom `DynamicCache` concatenation**:
   - Upstream `third_party/dKV-Cache/models/modeling_llada_dkv_cache_decode.py` stores post-RoPE keys in a custom `DynamicCache` ordered as `[cached_tokens, active_tokens]` and applies RoPE via `get_pos_rotary_embedding_cache(cache_position)`.
   - To run unmodified on `third_party/Fast-dLLM/v1/llada/model/modeling_llada.py` and expose full-sequence-aligned `(1, H, T, D)` K/V tensors to `src/instrumentation.py`, `src/methods/dkv_cache.py` passes `replace_position = ~prv_transfer_idx` (scatters pre-RoPE active K/V into sequence order `[0..L-1]`) and uses a scoped context manager (`_dkv_rotary_context`) that applies exact non-contiguous positional RoPE to active queries `q` and standard `[0..L-1]` RoPE to full-sequence keys `k`.
   - Because bidirectional unmasked attention is permutation-invariant over the K/V axis, attention outputs are mathematically equivalent; verified directly against `third_party/dKV-Cache` on shared tiny-model weights (`tests/test_dkv_cache.py::test_dkv_cache_matches_third_party_reference`, exact token match for `cache_reloading_step=8` and `cache_reloading_step=3`).
2. **Default `cache_reloading_step=8`**:
   - Upstream `generation_utils/llada_dkv_cache_decode.py` has a function-signature default of `cache_reloading_step=2`, whereas the official LLaDA commands in `third_party/dKV-Cache/README.md` and the paper's LLaDA configuration use `cache_reloading_step=8`. `src/methods/dkv_cache.py` sets `DEFAULT_CACHE_RELOADING_STEP = 8` (still configurable via argument).
3. **Instrumentation compatibility for non-contiguous `replace_position` (`src/instrumentation.py`)**:
   - Updated `_infer_block_bounds` in `src/instrumentation.py` so non-contiguous or multi-block `replace_position` masks (like dKV-Cache's `~prv_transfer_idx`) fall through to `x_full` mask-based block-bound inference rather than asserting a single contiguous `block_length` span, and guarded the Prefix-Cache `past_len == s` branch with `and replace_position is None`.
4. **Return signature & minor alignment**:
   - `generate_with_dkv_cache` returns `(x, nfe)` to match Fast-dLLM's generation interface (upstream returns `x` only), omits unused `tokenizer` argument, and uses `torch.float64` for `remasking="random"` scores (matching Fast-dLLM `generate.py`).
   - Added a degenerate-case fallback (`if (active_counts > 0).all()`) to a full uncached pass if all tokens in the sequence are already unmasked, avoiding empty-query forward calls.
