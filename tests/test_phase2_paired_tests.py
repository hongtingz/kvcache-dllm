"""Unit tests for Phase 2 paired significance tests (analysis/phase2_paired_tests.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.phase2_paired_tests import (
    compute_paired_binary_comparison,
    run_phase2_paired_tests,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_compute_paired_binary_comparison_edge_cases():
    # Identical outcomes -> 0 flips, p = 1.0, CI = [0, 0]
    b = np.array([1, 1, 0, 1, 0])
    res_same = compute_paired_binary_comparison(b, b, n_bootstrap=1000, bootstrap_seed=0)
    assert res_same["total_flips"] == 0
    assert res_same["right_to_wrong"] == 0
    assert res_same["wrong_to_right"] == 0
    assert res_same["mcnemar_exact_p"] == 1.0
    assert res_same["diff_pp"] == 0.0
    assert res_same["bootstrap_ci_low_pp"] == 0.0
    assert res_same["bootstrap_ci_high_pp"] == 0.0
    assert res_same["significant_0_05"] is False

    # Highly asymmetric flips (10 R->W, 0 W->R) -> exact p = 2 * 0.5^10 = 2/1024
    base = np.array([1] * 20)
    meth = np.array([1] * 10 + [0] * 10)
    res_sig = compute_paired_binary_comparison(meth, base, n_bootstrap=5000, bootstrap_seed=0)
    assert res_sig["both_right"] == 10
    assert res_sig["both_wrong"] == 0
    assert res_sig["right_to_wrong"] == 10
    assert res_sig["wrong_to_right"] == 0
    assert res_sig["total_flips"] == 10
    assert res_sig["diff_pp"] == pytest.approx(-50.0)
    assert res_sig["mcnemar_exact_p"] == pytest.approx(2.0 / 1024.0)
    assert res_sig["significant_0_05"] is True
    assert res_sig["bootstrap_ci_high_pp"] < 0.0


def test_phase2_paired_tests_on_real_runs(tmp_path: Path):
    out_md = tmp_path / "phase2_paired_tests.md"
    out_csv = tmp_path / "phase2_paired_tests.csv"

    primary_df, pairwise_df = run_phase2_paired_tests(
        runs_tsv=REPO_ROOT / "results" / "runs.tsv",
        results_raw_dir=REPO_ROOT / "results" / "raw",
        out_md=out_md,
        out_csv=out_csv,
        n_bootstrap=10_000,
        bootstrap_seed=0,
    )

    assert out_md.exists()
    assert out_csv.exists()
    assert list(primary_df["method"]) == [
        "dkv-cache",
        "fast-dllm-prefix",
        "fast-dllm-dual",
    ]
    assert len(pairwise_df) == 3

    by_method = primary_df.set_index("method")
    assert int(by_method.loc["dkv-cache", "right_to_wrong"]) == 13
    assert int(by_method.loc["dkv-cache", "wrong_to_right"]) == 9
    assert int(by_method.loc["dkv-cache", "total_flips"]) == 22
    assert by_method.loc["dkv-cache", "mcnemar_exact_p"] == pytest.approx(0.523467, abs=1e-5)

    assert int(by_method.loc["fast-dllm-prefix", "right_to_wrong"]) == 16
    assert int(by_method.loc["fast-dllm-prefix", "wrong_to_right"]) == 15
    assert int(by_method.loc["fast-dllm-prefix", "total_flips"]) == 31
    assert by_method.loc["fast-dllm-prefix", "mcnemar_exact_p"] == pytest.approx(1.0, abs=1e-6)

    assert int(by_method.loc["fast-dllm-dual", "right_to_wrong"]) == 21
    assert int(by_method.loc["fast-dllm-dual", "wrong_to_right"]) == 15
    assert int(by_method.loc["fast-dllm-dual", "total_flips"]) == 36
    assert by_method.loc["fast-dllm-dual", "mcnemar_exact_p"] == pytest.approx(0.405032, abs=1e-5)

    # None of the methods are significantly different from no-cache on 200 problems
    assert not primary_df["significant_0_05"].any()
    assert not pairwise_df["significant_0_05"].any()

    md = out_md.read_text(encoding="utf-8")
    assert "task_2.2_nocache_200" in md
    assert "task_2.2_dkv_200" in md
    assert "task_2.2_fast_prefix_200" in md
    assert "task_2.2_fast_dual_200" in md
    assert "Not significant on 200 problems" in md
