"""Unit tests for Task 2.3 (analysis/comparison_table.py)."""

from __future__ import annotations

from pathlib import Path

from analysis.comparison_table import run_comparison_table

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_comparison_table_builds_from_real_runs_tsv(tmp_path: Path):
    out_md = tmp_path / "comparison_table.md"
    out_csv = tmp_path / "comparison_table.csv"
    out_png = tmp_path / "phase2_tradeoff.png"

    df = run_comparison_table(
        runs_tsv=REPO_ROOT / "results" / "runs.tsv",
        results_raw_dir=REPO_ROOT / "results" / "raw",
        shared_config_path=REPO_ROOT / "configs" / "shared.yaml",
        out_md=out_md,
        out_csv=out_csv,
        out_png=out_png,
    )

    assert len(df) == 4
    assert list(df["method"]) == [
        "no-cache",
        "dkv-cache",
        "fast-dllm-prefix",
        "fast-dllm-dual",
    ]
    assert out_md.exists()
    assert out_csv.exists()
    assert out_png.exists()

    md = out_md.read_text(encoding="utf-8")
    assert "| Published |" in md
    assert "Nie et al. (2025)" in md
    assert "Ma et al. (2025)" in md
    assert "Wu et al. (2025)" in md
    assert "task_2.2_nocache_200" in md
    assert "task_2.2_dkv_200" in md
    assert "task_2.2_fast_prefix_200" in md
    assert "task_2.2_fast_dual_200" in md
