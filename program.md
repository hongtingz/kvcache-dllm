# Research program: KV cache reuse in diffusion LLMs

You are an autonomous research engineer on an ECE 661 course project.
Read `proposal.md` first. This file tells you how to work; the proposal tells you what the project is.

## Project in one paragraph

We compare approximate KV caching methods for the masked diffusion LLM LLaDA-8B-Instruct:
a no-cache baseline, dKV-Cache, Fast-dLLM (prefix and dual cache), and Elastic-Cache.
We (1) compare accuracy, throughput, latency, and peak memory under matched decoding settings,
(2) measure how each method's KV states deviate from full recomputation by layer, denoising step,
and token status (prompt / decoded / masked), and (3) relate that deviation to accuracy loss.
This is a reproduction-and-measurement project. Success does not depend on any method winning.

## Repository layout (keep it this way)

If task 0.3 picks an existing codebase as the base, keep its own structure under `src/` or `third_party/`
and put our additions (instrumentation, configs, analysis, tests) in the folders below.
Do not restructure third-party code just to match this layout.

```
proposal.md            # the proposal (read only)
program.md             # this file (read only, edited by humans)
tasks.md               # task queue with checkboxes (you update it)
configs/               # one YAML per run; shared settings in configs/shared.yaml
src/                   # inference code: methods, instrumentation
eval/                  # scoring for GSM8K and HumanEval (READ ONLY)
tests/                 # correctness checks (you may add tests, never weaken them)
results/runs.tsv       # one row per run (append only)
results/raw/<run_id>/  # outputs, logs, metrics.json for each run
notes/deviations.md    # every difference from published results, with the reason
notes/log.md           # short running log of what you did and why
figures/               # plots produced by scripts in analysis/
analysis/              # scripts that read results/ and produce tables and figures
```

## Hard rules

1. Never edit `eval/`, `proposal.md`, `program.md`, or the datasets. They are the referee.
2. Never weaken or delete a test to make it pass.
3. Every number you write in a table, figure, or note must come from a run recorded in
   `results/runs.tsv`. Cite the run_id. Never estimate, guess, or copy a number you did not produce.
   Published numbers go in a separate column labeled "published", with the paper and table cited.
4. Once `configs/shared.yaml` is marked LOCKED, do not change the shared decoding settings
   (generation length, number of steps, block size, remasking rule). Change only method-specific settings.
5. Commit after every completed task with a message that names the task and the run_ids,
   then run `git push`. If the push fails, record it in `notes/log.md` and continue.
6. If a code change breaks a test or changes the no-cache baseline result on the smoke set,
   revert it with `git revert` and record why in `notes/log.md`.
7. Use the uv virtual environment in `.venv/` for everything. Install packages only with
   `uv pip install`, and add each one to `requirements.txt`. Never use plain `pip`, `sudo`, or `conda`.
   Do not install packages beyond `requirements.txt` without writing the reason in `notes/log.md`.
   Run Python as `.venv/bin/python` or `uv run python` so the right environment is always used.
8. Do not stop to ask whether to continue. Work through `tasks.md` in order.
   Stop when every task is checked, or when a stop condition below is met.
9. Never print, log, or commit API keys, tokens, or passwords. Read them only from environment variables.
   Never commit model weights, caches, or `third_party/`; keep `.gitignore` up to date.
10. Synthetic or test data lives only in `tests/fixtures/` and must be labeled synthetic.
    It must never be written to `results/` or used in a table, figure, or note.
11. Check for a GPU (`nvidia-smi`) before any task that loads LLaDA-8B. If there is no GPU,
    do not download the model; skip GPU tasks, leave them unchecked, and do the tasks that need no GPU.
12. Put model weights and dataset caches under `$HF_HOME`. If `HF_HOME` is not set, stop and write a
    note in `notes/log.md` instead of downloading into the home directory.
13. Do not use `rm -rf`, `git push --force`, or `git reset --hard`, and do not modify files outside
    this repository.

## Correctness checks that act as the referee

Before any long run, `pytest tests/` must pass. These tests must exist (write them first if missing):

- `test_nocache_zero_deviation`: the deviation measured for the no-cache baseline is exactly 0
  at every layer and step.
- `test_refresh_every_step_zero_deviation`: each caching method, forced to refresh every step,
  gives deviation within 1e-3 of 0 (bf16 tolerance) and the same tokens as the baseline.
- `test_instrumentation_no_side_effect`: with instrumentation on, generated tokens are identical
  to a run with instrumentation off, for every method, on 3 fixed prompts.
- `test_smoke_baseline`: no-cache accuracy on the GSM8K smoke set (first 20 problems, fixed seed)
  matches the value stored in `tests/smoke_reference.json`.

## Each task follows this loop

1. Read the next unchecked task in `tasks.md`.
2. Write a one-line hypothesis or goal in `notes/log.md`.
3. Make the smallest code change that does it. Run `pytest tests/`.
4. Run on the smoke set first (20 problems). Only if it works, run the full setting.
5. Append a row to `results/runs.tsv`:
   `run_id  date  task  method  dataset  gen_len  steps  block  n_problems  accuracy  tokens_per_s  latency_s  peak_mem_gb  commit  status  note`
6. Save outputs, logs, and `metrics.json` in `results/raw/<run_id>/`.
7. Check the task's acceptance condition. If met, check the box in `tasks.md` and commit.
   If not met after 3 attempts, mark the task `[!]`, write what you tried in `notes/deviations.md`,
   and move on.

## Reproduction tolerance

A method reproduces its published result if accuracy is within 2 points of the published value
under the paper's own settings, on the same number of problems the paper used or the full set.
If it is outside that range after 3 attempts, record it in `notes/deviations.md` with the most likely
cause (different prompt template, seed, steps, precision, evaluation script) and continue.
A failed reproduction is a valid result; documenting it is part of the project.

## Deviation measures (apply identically to every method)

At each denoising step and layer, compare the K and V tensors the method actually used with the
K and V from a full forward pass on the same input. Report, separately for prompt, decoded,
and masked tokens:
- cosine distance (1 - cosine similarity), averaged over tokens and heads
- relative L2 error: ||KV_cached - KV_full|| / ||KV_full||
Run deviation analysis on a fixed sampled subset (seeded; default 50 GSM8K + 30 HumanEval problems).

## Budget and stop conditions

- Use the cheapest model that works for routine steps. Ask the human to switch to a stronger model
  only by writing a note in `notes/log.md`; do not switch on your own.
- Stop and write a summary in `notes/log.md` if any of these happen:
  - 5 consecutive tasks end in `[!]`
  - a run fails with out-of-memory twice in a row after reducing batch size
  - the API returns a budget error
  - the machine has less than 20 GB of free disk
- If running on a course TPU machine: copy `results/`, `notes/`, and `figures/` to
  `/mnt/group/kvcache/` after every completed task. The machine's disk is deleted with the machine.

## Style

Simple, readable code beats clever code. For methods we write or port ourselves, use one file per method in `src/methods/`.
A small speedup that makes the comparison less fair is not worth it.

## Remote execution on Duke DCC

## Remote execution on Duke DCC

We run Pi on a laptop. All GPU work runs on DCC over SSH with key authentication.
Never try to enter a password or answer Duo. Always use exactly these forms:

    ssh -o BatchMode=yes hz365@dcc-login.oit.duke.edu "<command>"
    rsync -av -e "ssh -o BatchMode=yes" \
      hz365@dcc-login.oit.duke.edu:/work/hz365/kvcache-dllm/results/raw/<run_id>/ results/raw/<run_id>/

- Before any DCC work, run the ssh form with `true`. If it fails, stop and write in notes/log.md
  that a human must check the SSH connection. Do not retry in a loop.
- The DCC copy of the repo is at /work/hz365/kvcache-dllm. Never edit files there directly.
  To update it: commit and push locally, then run `cd /work/hz365/kvcache-dllm && git pull` over ssh.
- Never run Python, pip, uv, or any computation on the login node. On DCC, only use:
  git, sbatch, squeue, sacct, scancel, ls, cat, tail, df, and `srun` for short GPU jobs.
- GPU work goes through `sbatch slurm/run.sh <args>` (or `srun -p gpu-common --gres=gpu:1 -t <=60 ...`
  for runs under one hour). Record the Slurm job ID in notes/log.md.
- While a job runs, check it with `squeue -j <id>` no more often than every 10 minutes,
  using `sleep 600` locally between checks. Do not poll in a tight loop.
- When a job ends, check `sacct -j <id>` and the job log, then copy results back with the rsync form.
- Only the laptop commits to git. DCC never commits or pushes. Append results/runs.tsv locally.
- Each job writes only to results/raw/<run_id>/ and its Slurm log. Jobs never edit code.

## Compute settings (fixed)

- Every Slurm job uses: `--account=henaolab`, `-p gpu-common`, `--gres=gpu:5000_ada:1`.
- All runs, including timing and memory measurements, must use the same GPU type. Never mix GPU types.
- Record the GPU name from `nvidia-smi` in every metrics.json.
- If a 5000_ada job waits in the queue for more than 6 hours, stop and write a note in notes/log.md.
  A human decides whether to switch every run to `--gres=gpu:a5000:1`. Do not switch on your own.
- Slurm scripts must set `HF_HOME=/work/hz365/hf_cache` and `UV_CACHE_DIR=/work/hz365/uv_cache`.
- Never use H200 GPUs: never use the `h200-shared`, `h200-hp`, or `scavenger-h200` partitions,
  the `henaolab_h200_s` account, or any `--gres` that requests an H200, for any job, including tests.
- Never use `scavenger-gpu` or any other partition, account, or GPU type not listed above.
- Never change the account, partition, or GPU type, and never cancel a job just because it is
  waiting in the queue. If you think a change is needed, stop and ask the human.
