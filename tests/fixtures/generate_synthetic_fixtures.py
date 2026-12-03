#!/usr/bin/env python3
"""
Deterministic generator for SYNTHETIC Phase 3 & Phase 4 test fixtures.

WARNING: Produces SYNTHETIC test data ONLY (stored under tests/fixtures/synthetic_phase34/).
Never write synthetic fixtures to results/ or figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


SYNTHETIC_WARNING = "SYNTHETIC TEST DATA ONLY - NOT REAL EXPERIMENTAL RESULTS"
FIXTURE_ROOT = Path(__file__).resolve().parent / "synthetic_phase34"


def generate_fixtures(out_root: Path = FIXTURE_ROOT, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    raw_root = out_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    n_problems = 10
    n_layers = 4
    n_steps = 8
    block_steps = 4
    problem_ids = list(range(n_problems))

    # Synthetic method profiles (clearly artificial numbers for offline pipeline tests)
    methods = [
        {
            "method": "no-cache",
            "acc_run_id": "synthetic_2.2_nocache",
            "dev_run_id": "synthetic_3.2_nocache",
            "acc_200": 76.0,
            "tps": 12.0,
            "lat": 21.3,
            "mem": 18.2,
            "scale": 0.0,
            "wrong_ids": {7, 9},  # 8/10 correct on synthetic deviation set
        },
        {
            "method": "dkv-cache",
            "acc_run_id": "synthetic_2.2_dkv",
            "dev_run_id": "synthetic_3.2_dkv",
            "acc_200": 75.0,
            "tps": 22.5,
            "lat": 11.4,
            "mem": 19.1,
            "scale": 0.05,
            "wrong_ids": {7, 8, 9},  # 7/10 correct
        },
        {
            "method": "fast-dllm-prefix",
            "acc_run_id": "synthetic_2.2_fast_prefix",
            "dev_run_id": "synthetic_3.2_fast_prefix",
            "acc_200": 73.5,
            "tps": 29.0,
            "lat": 8.8,
            "mem": 19.0,
            "scale": 0.11,
            "wrong_ids": {5, 7, 8, 9},  # 6/10 correct
        },
        {
            "method": "fast-dllm-dual",
            "acc_run_id": "synthetic_2.2_fast_dual",
            "dev_run_id": "synthetic_3.2_fast_dual",
            "acc_200": 70.0,
            "tps": 38.0,
            "lat": 6.7,
            "mem": 19.4,
            "scale": 0.20,
            "wrong_ids": {4, 5, 6, 7, 8, 9},  # 4/10 correct
        },
    ]

    tsv_header = (
        "run_id\tdate\ttask\tmethod\tdataset\tgen_len\tsteps\tblock\tn_problems\t"
        "accuracy\ttokens_per_s\tlatency_s\tpeak_mem_gb\tcommit\tstatus\tnote\n"
    )
    tsv_rows: List[str] = [tsv_header]

    for m in methods:
        # Phase 2.2 synthetic matched-comparison row
        acc_dir = raw_root / m["acc_run_id"]
        acc_dir.mkdir(parents=True, exist_ok=True)
        with (acc_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "synthetic": True,
                    "warning": SYNTHETIC_WARNING,
                    "run_id": m["acc_run_id"],
                    "task": "2.2",
                    "method": m["method"],
                    "dataset": "gsm8k",
                    "n_problems": 200,
                    "accuracy": m["acc_200"],
                },
                f,
                indent=2,
            )
        tsv_rows.append(
            f"{m['acc_run_id']}\t2026-01-01\t2.2\t{m['method']}\tgsm8k\t256\t256\t32\t200\t"
            f"{m['acc_200']:.2f}\t{m['tps']:.2f}\t{m['lat']:.2f}\t{m['mem']:.2f}\t"
            f"synthetic\tok\tSYNTHETIC TEST DATA: Phase 2.2 fixture\n"
        )

        # Phase 3.2 synthetic deviation run
        dev_dir = raw_root / m["dev_run_id"]
        dev_dir.mkdir(parents=True, exist_ok=True)
        wrong_set = m["wrong_ids"]
        dev_acc = 100.0 * (n_problems - len(wrong_set)) / n_problems

        per_problem_payload = {
            "synthetic": True,
            "warning": SYNTHETIC_WARNING,
            "run_id": m["dev_run_id"],
            "method": m["method"],
            "problems": [
                {
                    "problem_id": pid,
                    "correct": pid not in wrong_set,
                    "extracted_gt": str(10 + pid),
                    "extracted_pred": str(10 + pid if pid not in wrong_set else 999),
                }
                for pid in problem_ids
            ],
        }
        with (dev_dir / "per_problem.json").open("w", encoding="utf-8") as f:
            json.dump(per_problem_payload, f, indent=2)

        with (dev_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "synthetic": True,
                    "warning": SYNTHETIC_WARNING,
                    "run_id": m["dev_run_id"],
                    "task": "3.2",
                    "method": m["method"],
                    "dataset": "gsm8k",
                    "n_problems": n_problems,
                    "accuracy": dev_acc,
                },
                f,
                indent=2,
            )

        records_path = dev_dir / "deviation_records.jsonl"
        with records_path.open("w", encoding="utf-8") as f:
            for pid in problem_ids:
                is_wrong = pid in wrong_set
                # Wrong synthetic problems have slightly higher drift multiplier so tests can verify ordering
                prob_mult = (1.35 if is_wrong else 0.85) * float(rng.uniform(0.92, 1.08))

                for step in range(n_steps):
                    step_in_block = step % block_steps
                    in_second_block = step >= block_steps

                    # Match real token-status availability from KVDeviationTracker:
                    # - no decoded tokens at step 0
                    # - no masked_future tokens in the final block
                    prompt_tokens = 16
                    decoded_tokens = step * 2
                    masked_in_block_tokens = 8 - (step_in_block * 2)
                    masked_future_tokens = 0 if in_second_block else 8
                    masked_tokens = masked_in_block_tokens + masked_future_tokens
                    all_tokens = prompt_tokens + decoded_tokens + masked_tokens

                    status_counts: Dict[str, int] = {
                        "all": all_tokens,
                        "prompt": prompt_tokens,
                        "decoded": decoded_tokens,
                        "masked": masked_tokens,
                        "masked_in_block": masked_in_block_tokens,
                        "masked_future": masked_future_tokens,
                    }

                    for layer in range(n_layers):
                        depth_factor = (layer + 1) / n_layers

                        for status, count in status_counts.items():
                            if count == 0:
                                continue

                            if m["method"] == "no-cache":
                                k_l2 = 0.0
                                v_l2 = 0.0
                                k_cos = 0.0
                                v_cos = 0.0
                            else:
                                # Block-boundary refresh at step 0 and 4 for Fast-dLLM methods
                                if m["method"].startswith("fast-dllm") and step_in_block == 0:
                                    base_drift = 0.0
                                else:
                                    step_factor = (step_in_block / (block_steps - 1)) if m["method"].startswith("fast-dllm") else ((step + 1) / n_steps)
                                    status_mult = {
                                        "prompt": 0.9 if m["method"].startswith("fast-dllm") else 0.25,
                                        "decoded": 1.25,
                                        "masked": 0.95 if m["method"] == "fast-dllm-dual" else 0.45,
                                        "masked_in_block": 0.40,
                                        "masked_future": 1.35 if m["method"] == "fast-dllm-dual" else 0.35,
                                        "all": 1.0,
                                    }[status]
                                    base_drift = m["scale"] * depth_factor * step_factor * status_mult * prob_mult

                                if base_drift == 0.0:
                                    k_l2 = v_l2 = k_cos = v_cos = 0.0
                                else:
                                    k_l2 = float(max(0.0, base_drift * rng.uniform(0.92, 1.08)))
                                    v_l2 = float(max(0.0, base_drift * 1.15 * rng.uniform(0.92, 1.08)))
                                    k_cos = float(min(1.0, max(0.0, 0.25 * (k_l2 ** 1.4))))
                                    v_cos = float(min(1.0, max(0.0, 0.28 * (v_l2 ** 1.4))))

                            rec = {
                                "problem_id": pid,
                                "step": step,
                                "layer": layer,
                                "token_status": status,
                                "num_tokens": count,
                                "k_l2_dev": round(k_l2, 6),
                                "k_cos_dev": round(k_cos, 6),
                                "k_cos_sim": round(1.0 - k_cos, 6),
                                "v_l2_dev": round(v_l2, 6),
                                "v_cos_dev": round(v_cos, 6),
                                "v_cos_sim": round(1.0 - v_cos, 6),
                            }
                            f.write(json.dumps(rec) + "\n")

        tsv_rows.append(
            f"{m['dev_run_id']}\t2026-01-01\t3.2\t{m['method']}\tgsm8k\t256\t256\t32\t{n_problems}\t"
            f"{dev_acc:.2f}\t{m['tps'] * 0.5:.2f}\t{m['lat'] * 2.0:.2f}\t{m['mem']:.2f}\t"
            f"synthetic\tok\tSYNTHETIC TEST DATA: Phase 3.2 fixture\n"
        )

    tsv_path = out_root / "synthetic_runs.tsv"
    tsv_path.write_text("".join(tsv_rows), encoding="utf-8")
    return out_root


if __name__ == "__main__":
    root = generate_fixtures()
    print(f"Generated SYNTHETIC fixtures under {root}")
