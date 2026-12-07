# Phase 2 Matched Comparison Table — LLaDA-8B-Instruct on GSM8K

Generated from `results/runs.tsv` by `analysis/comparison_table.py`.

**Locked shared settings (`configs/shared.yaml`):** status=`LOCKED`, dataset=`gsm8k` (`n=200` comparison set, `seed=0`), prompt=`llada_4shot_opencompass`, `gen_length=256`, `steps=256`, `block_length=32`, parallel decoding OFF (`threshold=None`, `factor=None`), `remasking=low_confidence`, `temperature=0.0`, `cache_reloading_step=8` (dKV-Cache), `warmup_problems=2` excluded from timing/VRAM.

## Table 1: Matched Comparison (Phase 2, `n = 200` GSM8K problems, NVIDIA RTX 5000 Ada)

| Method | Accuracy (%) | Δ Acc (pp) | Throughput (tok/s) | Latency (s/prob) | Speedup | Peak Mem (GB) | Published | Run ID |
|---|---:|---:|---:|---:|---:|---:|---|---|
| No-Cache | 81.50% (163/200) | +0.00 | 3.57 | 71.695 | 1.00× | 18.867 | 77.5% (Nie et al. (2025), Table 4 (4-shot)) | `task_2.2_nocache_200` |
| dKV-Cache | 79.50% (159/200) | -2.00 | 9.63 | 26.575 | 2.70× | 21.538 | 78.85% (Ma et al. (2025), Table 1 (0-shot, Decode)) | `task_2.2_dkv_200` |
| Fast-dLLM (Prefix) | 81.00% (162/200) | -0.50 | 12.73 | 20.113 | 3.56× | 20.752 | 79.5% (Wu et al. (2025), Table 1 (5-shot, PrefixCache)) | `task_2.2_fast_prefix_200` |
| Fast-dLLM (Dual) | 78.50% (157/200) | -3.00 | 13.65 | 18.758 | 3.82× | 19.795 | 76.9% (Wu et al. (2025), Table 5 (8-shot, DualCache+Parallel)) | `task_2.2_fast_dual_200` |

> **Note on the `Published` column:** Each published figure was evaluated on the full 1,319-problem GSM8K test set under that paper's own prompt and decoding configuration (varying shot count, prompt length, and parallel decoding). Our Phase 1 runs reproduce those paper-specific settings on the 200-problem comparison set (Table 2); our Phase 2 runs (Table 1) hold every shared setting fixed so that throughput, latency, peak VRAM, and accuracy isolate KV caching alone.

## Table 2: Phase 1 (Paper Settings) vs Phase 2 (Matched Settings)

| Method | Phase 1 Prompt | Phase 1 Avg Prompt Len | Phase 1 Avg NFE | Phase 1 Threshold | Phase 1 Acc (%) | Phase 1 Tok/s | Phase 2 Acc (%) | Phase 2 Tok/s | Phase 1 Run ID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| No-Cache | `llada_4shot_opencompass` | 1523.6 | 256.0 | OFF | 81.50% | 3.65 | 81.50% | 3.57 | `task_1.1_nocache_200` |
| dKV-Cache | `dkv_zero_shot` | 87.8 | 256.0 | OFF | 77.00% | 19.37 | 79.50% | 9.63 | `task_1.2_dkv_200` |
| Fast-dLLM (Prefix) | `lm_eval_5shot` | 1070.6 | 256.0 | OFF | 82.00% | 14.76 | 81.00% | 12.73 | `task_1.3_fast_prefix_200` |
| Fast-dLLM (Dual) | `lm_eval_8shot` | 1806.6 | 86.6 | 0.9 | 77.50% | 30.95 | 78.50% | 13.65 | `task_1.4_fast_dual_200` |
