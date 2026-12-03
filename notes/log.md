# Research Log

## Task 0.2: Clone third-party repositories into third_party/
- Goal: Clone required third-party repositories (d2Cache, dKV-Cache, Fast-dLLM, Elastic-Cache, LLaDA) into third_party/ and record their commit hashes.
- Cloned repositories and commit hashes:
  - `third_party/d2Cache`: `dc6badb02ce01404f5b75bd122c2ade5c92eda57` (https://github.com/Kamichanw/d2Cache)
  - `third_party/dKV-Cache`: `49a76fcc43b744ec2d960137f216e419317138b1` (https://github.com/horseee/dKV-Cache)
  - `third_party/Fast-dLLM`: `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` (https://github.com/NVlabs/Fast-dLLM)
  - `third_party/Elastic-Cache`: `1960d8fc6231205a1ae4ebba3898d475e339f7e1` (https://github.com/VILA-Lab/Elastic-Cache)
  - `third_party/LLaDA`: `9182493720ed723ef8031210d85959364e51cbe0` (https://github.com/ML-GSAI/LLaDA)

## Task 0.4: Project layout, requirements.txt, runs.tsv, and dataset sampling
- Created project directory structure specified in `program.md`:
  - `configs/`, `src/`, `src/methods/`, `eval/`, `tests/`, `results/`, `results/raw/`, `notes/`, `figures/`, `analysis/`.
- Created `results/runs.tsv` with the standard 16-column tab-separated header:
  `run_id\tdate\ttask\tmethod\tdataset\tgen_len\tsteps\tblock\tn_problems\taccuracy\ttokens_per_s\tlatency_s\tpeak_mem_gb\tcommit\tstatus\tnote`
- Created `requirements.txt` with dependencies (`torch`, `transformers`, `accelerate`, `datasets`, `numpy`, `pyyaml`, `pytest`, `tqdm`).
- Created `notes/deviations.md`.
- Implemented read-only referee modules: `eval/gsm8k.py` and `eval/humaneval.py`.
- Sampled dataset problem IDs from GSM8K test split (1319 problems):
  - Comparison set: 200 problems sampled with seed 0, saved to `configs/gsm8k_ids.json`.
  - Deviation set: 30 problems sampled from the comparison set with seed 0, saved to `configs/deviation_ids.json`.
  - Verified that all IDs are valid and deviation set is a strict subset of comparison set.

