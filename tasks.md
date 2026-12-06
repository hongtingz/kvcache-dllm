# Task queue (starting from an empty repository)

Status: [ ] to do, [x] done, [!] blocked (see notes/deviations.md)
Priority: MUST tasks first. Do SHOULD tasks only after all MUST tasks are [x] or [!].
Do COULD tasks only if time remains. The poster deadline is December 9, 2026.

Default sample sizes unless a task says otherwise:
- Smoke set: first 20 GSM8K test problems.
- Comparison set: 200 GSM8K test problems sampled with seed 0 (save the IDs in configs/gsm8k_ids.json).
- Deviation set: 30 GSM8K problems from the comparison set, seed 0 (save IDs in configs/deviation_ids.json).

## Phase 0: Bootstrap (MUST)
- [x] 0.1 Check the machine: GPU name, memory, CUDA and torch versions, free disk. Write them in notes/log.md.
      Stop and report if GPU memory is below 24 GB.
- [x] 0.2 Clone these repositories into third_party/ and record each commit hash in notes/log.md:
      - https://github.com/Kamichanw/d2Cache (Research dLLM: shared codebase with several KV caching baselines)
      - https://github.com/horseee/dKV-Cache
      - the Fast-dLLM repository linked from https://nvlabs.github.io/Fast-dLLM
      - the Elastic-Cache repository linked from https://vila-lab.github.io/elastic-cache-webpage/
      - the official LLaDA repository
- [x] 0.3 Read the Research dLLM README and code. Write in notes/log.md which of these it already implements
      for LLaDA-8B-Instruct: no-cache, dKV-Cache, Fast-dLLM prefix cache, Fast-dLLM dual cache, Elastic-Cache.
      Decide the base codebase: use Research dLLM if it covers at least no-cache, dKV-Cache, and Fast-dLLM.
      Otherwise use the Fast-dLLM repository as the base. Write the decision and the reason.
- [x] 0.4 Create the project layout from program.md, requirements.txt, and results/runs.tsv with its header row.
- [x] 0.5 Download LLaDA-8B-Instruct and generate one GSM8K answer with no cache. Record time and peak memory.
- [ ] 0.6 Write the four referee tests from program.md and tests/smoke_reference.json. Accept: `pytest tests/` passes.

## Phase 1: Reproduce (MUST, reduced)
Use each method's paper settings at gen_len 256 on the 200-problem comparison set (not the full test set).
Compare with published values; a gap from the subset is expected, so record it rather than chase it.
- [ ] 1.1 No-cache baseline, GSM8K.
- [ ] 1.2 dKV-Cache, GSM8K.
- [ ] 1.3 Fast-dLLM prefix cache, GSM8K.
- [ ] 1.4 Fast-dLLM dual cache, GSM8K.

## Phase 2: Matched comparison (MUST)
- [ ] 2.1 Write configs/shared.yaml (gen_len 256, steps, block size, remasking rule) and mark it LOCKED.
- [ ] 2.2 Run no-cache, dKV-Cache, Fast-dLLM prefix, Fast-dLLM dual on the GSM8K comparison set.
      Record accuracy, tokens/s, latency, peak memory. Accept: 4 rows with status ok.
- [ ] 2.3 analysis/comparison_table.py writes figures/comparison_table.md with a "published" column.

## Phase 3: Deviation (MUST)
- [ ] 3.1 Add instrumentation: per step and layer, compare the K/V a method used with a full forward pass on
      the same input. Compute metrics on the fly; store only the numbers, never the full K/V tensors.
      Accept: all referee tests pass.
- [ ] 3.2 Run the deviation analysis for the 3 caching settings on the 30-problem deviation set.
- [ ] 3.3 analysis/deviation_plots.py: layer x step heatmaps per method and token status; line plots by token status.

## Phase 4: Relate deviation to accuracy (MUST)
- [ ] 4.1 Per method: mean deviation vs accuracy drop from no-cache. Scatter plot and a small table.
- [ ] 4.2 Per problem: compare deviation for correct vs wrong answers. Report sample sizes; do not overclaim.
- [ ] 4.3 notes/findings.md: 5 to 8 bullet points, each citing run_ids and figures, plus a Limitations list
      that names every skipped task.

## Phase 5: Extensions (SHOULD)
- [ ] 5.1 Elastic-Cache: integrate into the base codebase, reproduce on GSM8K, add to Phases 2 to 4.
- [ ] 5.2 HumanEval (all 164 problems), gen_len 256, for every method in Phase 2.

## Phase 6: Extensions (COULD)
- [ ] 6.1 Repeat Phase 2 and 3.2 at gen_len 512.
- [ ] 6.2 Full GSM8K test set for the no-cache baseline and the best caching method.
