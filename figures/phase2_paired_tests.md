# Phase 2 Paired Significance Tests — LLaDA-8B-Instruct on GSM8K

Generated from `results/runs.tsv` and per-problem `predictions.jsonl` files by `analysis/phase2_paired_tests.py`.

- **Matched comparison set:** `n = 200` GSM8K problems (`configs/gsm8k_ids.json`, `configs/shared.yaml` LOCKED, NVIDIA RTX 5000 Ada).
- **Baseline:** No-Cache (`task_2.2_nocache_200`): **81.50%** (`163/200`).
- **Significance test:** Two-sided exact McNemar's test (`scipy.stats.binomtest` on discordant problem pairs, $H_0: P(\text{R}\to\text{W}) = P(\text{W}\to\text{R})$).
- **Confidence interval:** Paired percentile bootstrap 95% CI on per-problem accuracy differences ($B = 10,000$ resamples, `seed = 0`).

## Table 1: Caching Methods vs. No-Cache Baseline (Paired on Same 200 Problems)

| Method | Run ID | Acc (%) | Δ Acc vs No-Cache (pp) | Paired Bootstrap 95% CI (pp) | Both Right | Both Wrong | Flips R→W | Flips W→R | Total Flips | McNemar Exact p | Significance (α = 0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dKV-Cache | `task_2.2_dkv_200` | 79.50% (159/200) | -2.00 | [-6.50, +2.50] | 150 | 28 | 13 | 9 | 22 (11.0%) | 0.5235 | Not significant on 200 problems |
| Fast-dLLM (Prefix) | `task_2.2_fast_prefix_200` | 81.00% (162/200) | -0.50 | [-6.00, +5.00] | 147 | 22 | 16 | 15 | 31 (15.5%) | 1.0000 | Not significant on 200 problems |
| Fast-dLLM (Dual) | `task_2.2_fast_dual_200` | 78.50% (157/200) | -3.00 | [-9.00, +3.00] | 142 | 22 | 21 | 15 | 36 (18.0%) | 0.4050 | Not significant on 200 problems |

## Table 2: Supplemental Pairwise Comparisons Among Caching Methods

| Method A vs. Method B | Δ Acc (A − B, pp) | Paired Bootstrap 95% CI (pp) | Both Right | Both Wrong | B Right → A Wrong | B Wrong → A Right | Total Flips | McNemar Exact p | Significance (α = 0.05) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Fast-dLLM (Prefix) vs. dKV-Cache | +1.50 | [-4.00, +7.00] | 145 | 24 | 14 | 17 | 31 (15.5%) | 0.7201 | Not significant on 200 problems |
| Fast-dLLM (Dual) vs. Fast-dLLM (Prefix) | -2.50 | [-8.00, +3.00] | 143 | 24 | 19 | 14 | 33 (16.5%) | 0.4869 | Not significant on 200 problems |
| Fast-dLLM (Dual) vs. dKV-Cache | -1.00 | [-6.50, +4.50] | 143 | 27 | 16 | 14 | 30 (15.0%) | 0.8555 | Not significant on 200 problems |

> **Interpretation:** Every accuracy difference vs. No-Cache (and every supplemental pairwise comparison among caching methods) has McNemar exact $p \ge 0.405$ and a 95% paired bootstrap CI spanning zero, so none of the accuracy differences are statistically significant on 200 problems. However, caching changes individual problem outcomes in both directions (right-to-wrong and wrong-to-right flips largely offset each other).
