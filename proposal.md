# Understanding KV Cache Reuse in Diffusion LLMs

ECE 661 Course Project Proposal

Bingshuo Qian (bq19), Hongting Zhang (hz365), Miaoli Zhang (mz281)
Topic #10 (own proposed project), Group 17
October 26, 2026

## 1 Problem and Objectives

Masked diffusion language models (dLLMs) such as LLaDA [8] generate text by iteratively unmasking a fully masked response under bidirectional attention. Because every token attends to every other token, the key/value (KV) states of a token can change whenever other tokens are revealed, so the exact KV cache used in autoregressive decoding does not apply. Recent methods therefore reuse approximate KV states across denoising steps and refresh them on fixed or adaptive schedules. How far the reused states deviate from full recomputation, and how that deviation translates into accuracy loss, is not well understood. This question also matters for compressing the cache: quantizing the reused KV states would add its own error on top of the error from reuse [9], so knowing where and how much the reused states already deviate is a prerequisite for deciding whether, and where, they can be stored at lower precision.

The objectives of this project are:

1. to compare representative approximate caching methods for masked dLLMs under matched decoding settings in accuracy, throughput, latency, and memory, and to check how closely they reproduce their published results;
2. to measure how the KV states used by each method deviate from those of full recomputation across layers, denoising steps, and token status (prompt, decoded, or still masked);
3. to relate this deviation to each method's accuracy loss relative to the no-cache baseline.

## 2 Current Practice and Its Limitations

dKV-Cache [6] reuses the K/V states of decoded tokens and recomputes those of masked tokens, caching a token's states one step after it is decoded. Fast-dLLM [10] decodes block by block and reuses K/V states outside the current block, refreshing them at block boundaries. Other methods decide adaptively what to recompute: dLLM-Cache [5] recomputes the response tokens whose value vectors changed most, d2Cache [4] updates masked tokens that are likely to be decoded soon, Elastic-Cache [7] refreshes deeper layers when the attention of the most-attended token changes, and EntropyCache [2] uses the entropy of newly decoded tokens to decide when to recompute.

Each of these methods is motivated by its own analysis of how KV states change across steps, using different measures: cosine similarity (Fast-dLLM, dLLM-Cache), Euclidean distance (dKV-Cache), PCA trajectories (d2Cache), the ℓ2 change of keys and values (Elastic-Cache), and the cosine distance of value vectors (EntropyCache). These analyses are mostly reported for LLaDA on a limited number of examples, and they describe how states change along the decoding trajectory rather than the deviation a specific caching method introduces relative to full recomputation. The comparisons in each paper also use settings chosen by its authors. To our knowledge, the deviation introduced by each method has not been measured across methods under matched settings.

## 3 Approach

We will implement four settings in one inference codebase built on the official LLaDA release: a no-cache baseline, dKV-Cache, Fast-dLLM (prefix and dual cache), and Elastic-Cache. Each method is ported from its official implementation where possible and first checked against its published results under its own settings; shared decoding hyperparameters (generation length, number of steps, block size, remasking rule) are then fixed across methods. All experiments use LLaDA-8B-Instruct.

For the comparison, we evaluate on GSM8K [3] and HumanEval [1] at generation lengths of 256 and 512 tokens, reporting accuracy (pass@1 for code), throughput, per-sample latency, and peak GPU memory. For the deviation analysis, we instrument decoding so that at each step the KV states used by a caching method are compared with those from a full forward pass on the same input, using measures adopted in prior work and applied identically to all methods. The deviation is then analyzed by layer, step, and token status, and related to accuracy loss. This analysis runs on a sampled subset of problems.

The approach is feasible because all three caching methods have public implementations on LLaDA. The work consists of reproduction and measurement and does not depend on a new method working.

## 4 Risks

- Methods may not reproduce their published results in a shared framework. We will validate each in its original setting first and document deviations.
- Comparing against full recomputation roughly doubles the cost per step. We will restrict this analysis to a sampled subset of problems.

## 5 Timeline and Division of Work

| Period | Milestones |
|---|---|
| Oct 27 – Nov 2 | Environment setup; LLaDA no-cache baseline; shared evaluation harness. |
| Nov 3 – Nov 9 | Port dKV-Cache, Fast-dLLM, and Elastic-Cache; validate against published results. |
| Nov 10 – Nov 16 | Matched-setting comparison; KV instrumentation; midterm check-in (Nov 16). |
| Nov 17 – Nov 23 | Deviation analysis by layer, step, and token status. |
| Nov 24 – Nov 30 | Relate deviation to accuracy loss. |
| Dec 1 – Dec 8 | Final figures and poster. |
| Dec 9 / Dec 11 | Poster session / final report. |

### Member Responsibilities

| Member | Responsibilities |
|---|---|
| Miaoli Zhang | Evaluation harness and metrics; no-cache baseline and dKV-Cache. |
| Hongting Zhang | Fast-dLLM and Elastic-Cache integration; throughput, latency, and memory profiling. |
| Bingshuo Qian | KV instrumentation and deviation analysis. |
| All | Poster and report writing. |

## 6 Expected Outcomes

The project will be considered successful if it delivers:

1. a single codebase that runs all four caching settings with shared configurations;
2. a comparison table of accuracy, throughput, latency, and memory on GSM8K and HumanEval under matched settings, with differences from published results explained;
3. measurements of how each method's KV states deviate from full recomputation across layers, steps, and token status, together with an analysis of how this deviation relates to accuracy loss.

## References

1. M. Chen et al. Evaluating large language models trained on code. arXiv:2107.03374, 2021.
2. M. Cheong, D. Son, W. Lim, and S. Yoo. EntropyCache: Decoded token entropy guided KV caching for diffusion language models. arXiv:2603.18489, 2026.
3. K. Cobbe et al. Training verifiers to solve math word problems. arXiv:2110.14168, 2021.
4. Y. Jiang et al. d2Cache: Accelerating diffusion-based LLMs via dual adaptive caching. ICLR 2026. arXiv:2509.23094.
5. Z. Liu et al. dLLM-Cache: Accelerating diffusion large language models with adaptive caching. ICML 2026. arXiv:2506.06295.
6. X. Ma, R. Yu, G. Fang, and X. Wang. dKV-Cache: The cache for diffusion language models. NeurIPS 2025.
7. Q. Nguyen-Tri, M. Ranjan, and Z. Shen. Attention is all you need for KV cache in diffusion LLMs. ICLR 2026. arXiv:2510.14973.
8. S. Nie et al. Large language diffusion models. NeurIPS 2025.
9. Y. Tai et al. KV cache quantization for diffusion language models. Findings of EMNLP 2026, pp. 16937–16951.
10. C. Wu et al. Fast-dLLM: Training-free acceleration of diffusion LLM by enabling KV cache and parallel decoding. ICLR 2026. arXiv:2505.22618.
