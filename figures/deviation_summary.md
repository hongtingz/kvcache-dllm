# KV Cache Deviation Summary (Phase 3)

| Method | Run ID | Status | n | K Rel-L2 (mean ± std) | V Rel-L2 (mean ± std) | K Cos Dist (mean ± std) | V Cos Dist (mean ± std) |
|---|---|---|---:|---:|---:|---:|---:|
| dKV-Cache | `task_3.2_dkv_dev30` | all | 30 | 0.0472 ± 0.0029 | 0.0816 ± 0.0043 | 0.0031 ± 0.0004 | 0.0076 ± 0.0008 |
| dKV-Cache | `task_3.2_dkv_dev30` | prompt | 30 | 0.0401 ± 0.0029 | 0.0696 ± 0.0052 | 0.0027 ± 0.0004 | 0.0065 ± 0.0009 |
| dKV-Cache | `task_3.2_dkv_dev30` | decoded | 30 | 0.0878 ± 0.0085 | 0.1448 ± 0.0115 | 0.0080 ± 0.0017 | 0.0189 ± 0.0037 |
| dKV-Cache | `task_3.2_dkv_dev30` | masked | 30 | 0.0545 ± 0.0103 | 0.1060 ± 0.0168 | 0.0038 ± 0.0022 | 0.0117 ± 0.0050 |
| dKV-Cache | `task_3.2_dkv_dev30` | masked_in_block | 30 | 0.0633 ± 0.0108 | 0.1197 ± 0.0174 | 0.0050 ± 0.0026 | 0.0148 ± 0.0059 |
| dKV-Cache | `task_3.2_dkv_dev30` | masked_future | 30 | 0.0498 ± 0.0063 | 0.0970 ± 0.0106 | 0.0032 ± 0.0011 | 0.0102 ± 0.0026 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | all | 30 | 0.0925 ± 0.0057 | 0.1555 ± 0.0076 | 0.0100 ± 0.0012 | 0.0229 ± 0.0024 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | prompt | 30 | 0.0848 ± 0.0051 | 0.1431 ± 0.0077 | 0.0095 ± 0.0011 | 0.0216 ± 0.0021 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | decoded | 30 | 0.1350 ± 0.0109 | 0.2162 ± 0.0149 | 0.0159 ± 0.0033 | 0.0347 ± 0.0061 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | masked | 30 | 0.0813 ± 0.0170 | 0.1550 ± 0.0267 | 0.0072 ± 0.0044 | 0.0215 ± 0.0094 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | masked_in_block | 30 | 0.0799 ± 0.0161 | 0.1465 ± 0.0246 | 0.0070 ± 0.0049 | 0.0195 ± 0.0099 |
| Fast-dLLM (Prefix) | `task_3.2_fast_prefix_dev30` | masked_future | 30 | 0.0792 ± 0.0100 | 0.1533 ± 0.0164 | 0.0066 ± 0.0022 | 0.0209 ± 0.0051 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | all | 30 | 0.1035 ± 0.0065 | 0.1731 ± 0.0088 | 0.0122 ± 0.0015 | 0.0293 ± 0.0030 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | prompt | 30 | 0.0848 ± 0.0053 | 0.1431 ± 0.0082 | 0.0096 ± 0.0012 | 0.0217 ± 0.0025 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | decoded | 30 | 0.1394 ± 0.0103 | 0.2235 ± 0.0137 | 0.0170 ± 0.0031 | 0.0373 ± 0.0058 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | masked | 30 | 0.1824 ± 0.0222 | 0.3409 ± 0.0335 | 0.0338 ± 0.0087 | 0.1000 ± 0.0179 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | masked_in_block | 30 | 0.1182 ± 0.0207 | 0.2148 ± 0.0326 | 0.0145 ± 0.0069 | 0.0407 ± 0.0145 |
| Fast-dLLM (Dual) | `task_3.2_fast_dual_dev30` | masked_future | 30 | 0.2032 ± 0.0184 | 0.3835 ± 0.0281 | 0.0398 ± 0.0083 | 0.1187 ± 0.0176 |
