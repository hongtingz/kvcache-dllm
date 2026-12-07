# Mean KV Deviation vs Accuracy Drop by Method (Phase 4.1)

| Method | Acc Run ID | Dev Run ID | n (acc / dev) | Accuracy (%) | Acc Drop vs No-Cache (pp) | Mean K Rel-L2 | Mean V Rel-L2 | Mean K Cos Dist | Mean V Cos Dist |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| No-Cache | `task_2.2_nocache_200` | `exact-zero (no-cache)` | 200 / 0 | 81.50 | +0.00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| dKV-Cache | `task_2.2_dkv_200` | `task_3.2_dkv_dev30` | 200 / 30 | 79.50 | +2.00 | 0.0472 | 0.0816 | 0.0031 | 0.0076 |
| Fast-dLLM (Prefix) | `task_2.2_fast_prefix_200` | `task_3.2_fast_prefix_dev30` | 200 / 30 | 81.00 | +0.50 | 0.0925 | 0.1555 | 0.0100 | 0.0229 |
| Fast-dLLM (Dual) | `task_2.2_fast_dual_200` | `task_3.2_fast_dual_dev30` | 200 / 30 | 78.50 | +3.00 | 0.1035 | 0.1731 | 0.0122 | 0.0293 |

_Notes:_ Positive accuracy drop indicates lower accuracy than the no-cache baseline. Across n=4 methods, descriptive correlation with accuracy drop is r=0.600 (ρ=0.800) for mean K/V relative L2 and r=0.571 (ρ=0.800) for mean K/V cosine distance (small number of methods; descriptive only, do not overclaim significance).
