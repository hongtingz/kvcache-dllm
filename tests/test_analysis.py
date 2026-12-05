"""
Tests for Phase 3 & Phase 4 analysis scripts (using ONLY synthetic fixtures in
tests/fixtures/synthetic_phase34/) and for Duke DCC Slurm script (slurm/run.sh).

Per program.md Hard Rule 10:
- All outputs in these tests are written exclusively to pytest's `tmp_path`.
- Synthetic fixtures are never written to `results/` or `figures/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.deviation_plots import (
    compute_layer_step_grid,
    run_deviation_plots,
)
from analysis.deviation_vs_accuracy import run_deviation_vs_accuracy
from analysis.io_utils import (
    SYNTHETIC_BANNER_TEXT,
    load_deviation_records,
)
from analysis.per_problem_deviation import (
    compare_correct_vs_wrong,
    run_per_problem_deviation,
)
from src.slurm_config import FIXED_SLURM_DIRECTIVES

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "synthetic_phase34"
FIXTURE_TSV = FIXTURE_DIR / "synthetic_runs.tsv"
FIXTURE_RAW = FIXTURE_DIR / "raw"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Missing PNG file: {path}"
    data = path.read_bytes()
    assert len(data) > 1000, f"PNG file unexpectedly small ({len(data)} bytes): {path}"
    assert data.startswith(PNG_MAGIC), f"File is not a valid PNG: {path}"


# ---------------------------------------------------------------------------
# 1. Duke DCC Slurm script verification
# ---------------------------------------------------------------------------

def test_slurm_run_script_directives_and_syntax():
    for script_name in ("run.sh", "setup.sh"):
        slurm_script = REPO_ROOT / "slurm" / script_name
        assert slurm_script.exists(), f"slurm/{script_name} does not exist"
        assert os.access(slurm_script, os.X_OK), f"slurm/{script_name} should be executable"

        content = slurm_script.read_text(encoding="utf-8")
        assert f"#SBATCH --account={FIXED_SLURM_DIRECTIVES['account']}" in content
        assert (
            f"#SBATCH --partition={FIXED_SLURM_DIRECTIVES['partition']}" in content
            or f"#SBATCH -p {FIXED_SLURM_DIRECTIVES['partition']}" in content
        )
        assert f"#SBATCH --gres={FIXED_SLURM_DIRECTIVES['gres']}" in content
        assert "#SBATCH --mem=64G" in content
        assert "#SBATCH --cpus-per-task=8" in content
        assert ".venv/bin/activate" in content or "source" in content
        assert "HF_HOME" in content
        assert "UV_CACHE_DIR" in content
        assert "/work" in content

        res = subprocess.run(["bash", "-n", str(slurm_script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed on slurm/{script_name}: {res.stderr}"


# ---------------------------------------------------------------------------
# 2. Synthetic fixture labeling checks
# ---------------------------------------------------------------------------

def test_synthetic_fixtures_are_clearly_labeled():
    assert FIXTURE_TSV.exists()
    tsv_text = FIXTURE_TSV.read_text(encoding="utf-8")
    assert "SYNTHETIC TEST DATA" in tsv_text

    for metrics_file in FIXTURE_RAW.glob("*/metrics.json"):
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        assert payload.get("synthetic") is True, f"Missing synthetic=True in {metrics_file}"
        assert "SYNTHETIC" in payload.get("warning", "").upper()

    for pp_file in FIXTURE_RAW.glob("*/per_problem.json"):
        payload = json.loads(pp_file.read_text(encoding="utf-8"))
        assert payload.get("synthetic") is True, f"Missing synthetic=True in {pp_file}"
        assert "SYNTHETIC" in payload.get("warning", "").upper()


# ---------------------------------------------------------------------------
# 3. Phase 3 (Task 3.3): analysis/deviation_plots.py
# ---------------------------------------------------------------------------

def test_phase3_layer_step_grid_handles_missing_statuses():
    df = load_deviation_records(FIXTURE_RAW / "synthetic_3.2_fast_dual")

    decoded_grid = compute_layer_step_grid(df, "k_l2_dev", "decoded")
    # Step 0 has no decoded tokens -> must be NaN rather than crashing or 0
    assert decoded_grid[0].isna().all()
    # Refresh step 4 has decoded tokens with 0.0 deviation
    assert (decoded_grid[4] == 0.0).all()
    # Cached step 5 has positive deviation
    assert (decoded_grid[5] > 0.0).all()

    future_grid = compute_layer_step_grid(df, "k_l2_dev", "masked_future")
    # Final block (steps 4..7) has no masked_future tokens -> NaN
    assert future_grid[[4, 5, 6, 7]].isna().all().all()
    # Cached steps 1..3 in block 0 have positive deviation
    assert (future_grid[[1, 2, 3]] > 0.0).all().all()


def test_phase3_deviation_plots_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "phase3_out"
    outputs = run_deviation_plots(
        runs_tsv=FIXTURE_TSV,
        raw_dir=FIXTURE_RAW,
        output_dir=out_dir,
        task="3.2",
        dataset="gsm8k",
        metrics=("k_l2_dev", "v_cos_dev"),
    )

    assert len(outputs["figures"]) > 0
    for fig_path in outputs["figures"]:
        _assert_valid_png(fig_path)

    # Verify key expected figures exist
    for metric in ("k_l2_dev", "v_cos_dev"):
        _assert_valid_png(out_dir / f"heatmap_{metric}_by_method_status.png")
        _assert_valid_png(out_dir / f"deviation_by_step_{metric}.png")
        _assert_valid_png(out_dir / f"deviation_by_layer_{metric}.png")
        _assert_valid_png(out_dir / f"deviation_methods_comparison_{metric}.png")
        _assert_valid_png(out_dir / f"heatmap_fast-dllm-dual_{metric}.png")

    csv_path = out_dir / "deviation_summary.csv"
    md_path = out_dir / "deviation_summary.md"
    assert csv_path.exists() and md_path.exists()

    summary_df = pd.read_csv(csv_path)
    all_rows = summary_df[summary_df["token_status"] == "all"].set_index("method")
    assert all_rows.loc["no-cache", "k_l2_dev_mean"] == 0.0
    assert (
        all_rows.loc["no-cache", "k_l2_dev_mean"]
        < all_rows.loc["dkv-cache", "k_l2_dev_mean"]
        < all_rows.loc["fast-dllm-prefix", "k_l2_dev_mean"]
        < all_rows.loc["fast-dllm-dual", "k_l2_dev_mean"]
    )

    md_text = md_path.read_text(encoding="utf-8")
    assert SYNTHETIC_BANNER_TEXT in md_text
    assert "synthetic_3.2_fast_dual" in md_text
    assert "synthetic_3.2_dkv" in md_text


def test_phase3_cli_invocation(tmp_path: Path):
    out_dir = tmp_path / "phase3_cli"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "deviation_plots.py"),
            "--runs-tsv", str(FIXTURE_TSV),
            "--raw-dir", str(FIXTURE_RAW),
            "--output-dir", str(out_dir),
            "--task", "3.2",
            "--metrics", "k_l2_dev",
            "--exclude-nocache",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    _assert_valid_png(out_dir / "heatmap_k_l2_dev_by_method_status.png")
    assert not (out_dir / "heatmap_no-cache_k_l2_dev.png").exists()


# ---------------------------------------------------------------------------
# 4. Phase 4.1: analysis/deviation_vs_accuracy.py
# ---------------------------------------------------------------------------

def test_phase4_1_deviation_vs_accuracy_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "phase4_1_out"
    outputs = run_deviation_vs_accuracy(
        runs_tsv=FIXTURE_TSV,
        raw_dir=FIXTURE_RAW,
        output_dir=out_dir,
        accuracy_task="2.2",
        deviation_task="3.2",
        dataset="gsm8k",
    )

    assert len(outputs["figures"]) == 2
    for fig_path in outputs["figures"]:
        _assert_valid_png(fig_path)

    table_csv = out_dir / "deviation_vs_accuracy_table.csv"
    table_md = out_dir / "deviation_vs_accuracy_table.md"
    assert table_csv.exists() and table_md.exists()

    df = pd.read_csv(table_csv).set_index("method")
    assert set(df.index) == {"no-cache", "dkv-cache", "fast-dllm-prefix", "fast-dllm-dual"}
    assert df.loc["no-cache", "accuracy_drop_pp"] == pytest.approx(0.0)
    assert df.loc["dkv-cache", "accuracy_drop_pp"] == pytest.approx(1.0)
    assert df.loc["fast-dllm-prefix", "accuracy_drop_pp"] == pytest.approx(2.5)
    assert df.loc["fast-dllm-dual", "accuracy_drop_pp"] == pytest.approx(6.0)
    assert df.loc["no-cache", "kv_l2_dev_mean"] == pytest.approx(0.0)
    assert df.loc["fast-dllm-dual", "kv_l2_dev_mean"] > df.loc["fast-dllm-prefix", "kv_l2_dev_mean"]

    md_text = table_md.read_text(encoding="utf-8")
    assert SYNTHETIC_BANNER_TEXT in md_text
    assert "synthetic_2.2_fast_dual" in md_text
    assert "synthetic_3.2_fast_dual" in md_text
    assert "descriptive only" in md_text.lower()


def test_phase4_1_handles_missing_nocache_deviation_run(tmp_path: Path):
    """When Task 3.2 only ran caching methods (no no-cache deviation run), baseline still appears at (0, 0)."""
    out_dir = tmp_path / "phase4_1_no_base_dev"
    run_deviation_vs_accuracy(
        runs_tsv=FIXTURE_TSV,
        raw_dir=FIXTURE_RAW,
        output_dir=out_dir,
        accuracy_run_ids=[
            "synthetic_2.2_nocache",
            "synthetic_2.2_dkv",
            "synthetic_2.2_fast_prefix",
            "synthetic_2.2_fast_dual",
        ],
        deviation_run_ids=[
            "synthetic_3.2_dkv",
            "synthetic_3.2_fast_prefix",
            "synthetic_3.2_fast_dual",
        ],
    )
    df = pd.read_csv(out_dir / "deviation_vs_accuracy_table.csv").set_index("method")
    assert "no-cache" in df.index
    assert df.loc["no-cache", "kv_l2_dev_mean"] == 0.0
    assert df.loc["no-cache", "accuracy_drop_pp"] == 0.0
    assert "no-cache" in str(df.loc["no-cache", "deviation_run_id"]).lower()


def test_phase4_1_cli_invocation(tmp_path: Path):
    out_dir = tmp_path / "phase4_1_cli"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "deviation_vs_accuracy.py"),
            "--runs-tsv", str(FIXTURE_TSV),
            "--raw-dir", str(FIXTURE_RAW),
            "--output-dir", str(out_dir),
            "--accuracy-task", "2.2",
            "--deviation-task", "3.2",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    _assert_valid_png(out_dir / "deviation_vs_accuracy_drop.png")


# ---------------------------------------------------------------------------
# 5. Phase 4.2: analysis/per_problem_deviation.py
# ---------------------------------------------------------------------------

def test_phase4_2_per_problem_deviation_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "phase4_2_out"
    outputs = run_per_problem_deviation(
        runs_tsv=FIXTURE_TSV,
        raw_dir=FIXTURE_RAW,
        output_dir=out_dir,
        task="3.2",
        dataset="gsm8k",
        metrics=("kv_l2_dev", "kv_cos_dev"),
    )

    assert len(outputs["figures"]) == 4
    for fig_path in outputs["figures"]:
        _assert_valid_png(fig_path)

    table_csv = out_dir / "per_problem_deviation_table.csv"
    table_md = out_dir / "per_problem_deviation_table.md"
    flips_csv = out_dir / "per_problem_baseline_flips.csv"
    flips_md = out_dir / "per_problem_baseline_flips.md"
    assert table_csv.exists() and table_md.exists()
    assert flips_csv.exists() and flips_md.exists()

    df = pd.read_csv(table_csv)
    sub = df[(df["token_status"] == "all") & (df["metric"] == "kv_l2_dev")].set_index("method")
    assert set(sub.index) == {"dkv-cache", "fast-dllm-prefix", "fast-dllm-dual"}

    # Exact sample sizes from synthetic generator
    assert (sub.loc["dkv-cache", "n_correct"], sub.loc["dkv-cache", "n_wrong"]) == (7, 3)
    assert (sub.loc["fast-dllm-prefix", "n_correct"], sub.loc["fast-dllm-prefix", "n_wrong"]) == (6, 4)
    assert (sub.loc["fast-dllm-dual", "n_correct"], sub.loc["fast-dllm-dual", "n_wrong"]) == (4, 6)

    # Synthetic fixture gives wrong answers higher drift -> positive diff and positive Cliff's delta
    for method in ("dkv-cache", "fast-dllm-prefix", "fast-dllm-dual"):
        assert sub.loc[method, "diff_mean_wrong_minus_correct"] > 0.0
        assert sub.loc[method, "cliffs_delta"] > 0.0
        assert pd.notna(sub.loc[method, "mannwhitney_p"])
        assert "do not overclaim" in str(sub.loc[method, "sample_size_note"]).lower()

    # Baseline-flip stratification checks
    flips_df = pd.read_csv(flips_csv)
    dual_flips = flips_df[flips_df["method"] == "fast-dllm-dual"].set_index("outcome_bucket")
    assert dual_flips.loc["both_correct", "n_problems"] == 4
    assert dual_flips.loc["flipped_wrong", "n_problems"] == 4
    assert dual_flips.loc["both_wrong", "n_problems"] == 2
    assert dual_flips.loc["flipped_correct", "n_problems"] == 0

    md_text = table_md.read_text(encoding="utf-8")
    assert SYNTHETIC_BANNER_TEXT in md_text
    assert "synthetic_3.2_fast_dual" in md_text


def test_phase4_2_degenerate_single_outcome_group():
    """All-correct or all-wrong problems must not crash Mann-Whitney U and must report caveat."""
    pp_df = pd.DataFrame([
        {"problem_id": i, "token_status": "all", "correct": True, "kv_l2_dev": 0.05 + 0.01 * i}
        for i in range(5)
    ])
    summary = compare_correct_vs_wrong(
        pp_df,
        method="dkv-cache",
        run_id="synthetic_single_group",
        statuses=("all",),
        metrics=("kv_l2_dev",),
    )
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_correct"] == 5
    assert row["n_wrong"] == 0
    assert np.isnan(row["mannwhitney_p"])
    assert np.isnan(row["cliffs_delta"])
    assert "single outcome group" in row["sample_size_note"].lower()


def test_phase4_2_cli_invocation(tmp_path: Path):
    out_dir = tmp_path / "phase4_2_cli"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "analysis" / "per_problem_deviation.py"),
            "--runs-tsv", str(FIXTURE_TSV),
            "--raw-dir", str(FIXTURE_RAW),
            "--output-dir", str(out_dir),
            "--task", "3.2",
            "--metrics", "kv_l2_dev",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    _assert_valid_png(out_dir / "per_problem_correct_vs_wrong_kv_l2_dev.png")


# ---------------------------------------------------------------------------
# 6. Hard Rule 10 guardrail: synthetic data MUST NEVER write to figures/ or results/
# ---------------------------------------------------------------------------

def test_synthetic_guardrail_blocks_writing_to_repo_figures_and_results():
    figures_before = sorted((REPO_ROOT / "figures").iterdir())
    runs_before = (REPO_ROOT / "results" / "runs.tsv").read_text(encoding="utf-8")

    for forbidden in (REPO_ROOT / "figures", REPO_ROOT / "results"):
        with pytest.raises(ValueError, match="SYNTHETIC"):
            run_deviation_plots(
                runs_tsv=FIXTURE_TSV,
                raw_dir=FIXTURE_RAW,
                output_dir=forbidden,
                task="3.2",
                metrics=("k_l2_dev",),
            )
        with pytest.raises(ValueError, match="SYNTHETIC"):
            run_deviation_vs_accuracy(
                runs_tsv=FIXTURE_TSV,
                raw_dir=FIXTURE_RAW,
                output_dir=forbidden,
                accuracy_task="2.2",
                deviation_task="3.2",
            )
        with pytest.raises(ValueError, match="SYNTHETIC"):
            run_per_problem_deviation(
                runs_tsv=FIXTURE_TSV,
                raw_dir=FIXTURE_RAW,
                output_dir=forbidden,
                task="3.2",
                metrics=("kv_l2_dev",),
            )

    # Confirm figures/ and results/runs.tsv were completely untouched
    assert sorted((REPO_ROOT / "figures").iterdir()) == figures_before
    assert (REPO_ROOT / "results" / "runs.tsv").read_text(encoding="utf-8") == runs_before
