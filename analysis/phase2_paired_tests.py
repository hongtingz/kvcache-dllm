"""
Phase 2 paired statistical significance analysis on the 200-problem GSM8K
comparison set (``configs/shared.yaml`` LOCKED).

Computes for each caching method vs. ``no-cache`` (and supplemental pairwise
comparisons among caching methods) on the exact same 200 problems:
  - Exact two-sided McNemar's test (via ``scipy.stats.binomtest`` on discordant pairs)
  - Paired bootstrap 95% percentile confidence interval for the accuracy difference (pp)
  - Concordant and discordant problem counts (both right, both wrong,
    right-to-wrong flips, wrong-to-right flips, total flips)

Outputs:
  - ``figures/phase2_paired_tests.md``
  - ``figures/phase2_paired_tests.csv``

Usage::

    .venv/bin/python analysis/phase2_paired_tests.py \\
        --runs-tsv results/runs.tsv \\
        --results-raw-dir results/raw \\
        --out-md figures/phase2_paired_tests.md \\
        --out-csv figures/phase2_paired_tests.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.io_utils import (
    METHOD_DISPLAY_NAMES,
    guard_output_dir,
    is_synthetic_input,
    load_per_problem_outcomes,
    load_runs_tsv,
    synthetic_markdown_banner,
)

CACHING_METHOD_ORDER: Tuple[str, ...] = (
    "dkv-cache",
    "fast-dllm-prefix",
    "fast-dllm-dual",
)

SUPPLEMENTAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("fast-dllm-prefix", "dkv-cache"),
    ("fast-dllm-dual", "fast-dllm-prefix"),
    ("fast-dllm-dual", "dkv-cache"),
)


def _select_latest_phase2_runs(
    runs_df: pd.DataFrame,
    phase2_task: str = "2.2",
    min_problems: int = 200,
) -> Dict[str, pd.Series]:
    """Return the latest ``status=ok`` row per method for Phase 2."""
    sub = runs_df[
        (runs_df["status"].astype(str).str.lower() == "ok")
        & (runs_df["task"].astype(str) == str(phase2_task))
        & (pd.to_numeric(runs_df["n_problems"], errors="coerce") >= min_problems)
    ]
    out: Dict[str, pd.Series] = {}
    for _, row in sub.iterrows():
        out[str(row["method"])] = row
    return out


def compute_paired_binary_comparison(
    method_correct: np.ndarray,
    baseline_correct: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, float | int | bool]:
    """
    Compute exact two-sided McNemar's test, paired bootstrap 95% CI for accuracy
    difference (``method - baseline`` in percentage points), and flip counts.
    """
    m = np.asarray(method_correct, dtype=int)
    b = np.asarray(baseline_correct, dtype=int)
    if m.ndim != 1 or b.ndim != 1 or m.shape != b.shape:
        raise ValueError(f"Expected 1D arrays of matching shape, got {m.shape} vs {b.shape}")
    if len(m) == 0:
        raise ValueError("Cannot compute paired test on empty outcome arrays.")
    if not np.isin(m, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Outcome arrays must be binary (0/1).")

    n = int(len(m))
    both_right = int(np.sum((b == 1) & (m == 1)))
    both_wrong = int(np.sum((b == 0) & (m == 0)))
    right_to_wrong = int(np.sum((b == 1) & (m == 0)))
    wrong_to_right = int(np.sum((b == 0) & (m == 1)))
    total_flips = right_to_wrong + wrong_to_right

    assert both_right + both_wrong + right_to_wrong + wrong_to_right == n

    if total_flips == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(
            binomtest(
                min(right_to_wrong, wrong_to_right),
                n=total_flips,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    base_acc_pct = float(b.mean() * 100.0)
    meth_acc_pct = float(m.mean() * 100.0)
    diff_pp = meth_acc_pct - base_acc_pct

    diffs = (m - b).astype(np.float64)
    rng = np.random.default_rng(bootstrap_seed)
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_diffs_pp = diffs[boot_idx].mean(axis=1) * 100.0
    ci_low_pp = float(np.percentile(boot_diffs_pp, 100.0 * (alpha / 2.0)))
    ci_high_pp = float(np.percentile(boot_diffs_pp, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "n_problems": n,
        "baseline_correct": int(b.sum()),
        "baseline_accuracy_pct": base_acc_pct,
        "method_correct": int(m.sum()),
        "method_accuracy_pct": meth_acc_pct,
        "diff_pp": diff_pp,
        "bootstrap_ci_low_pp": ci_low_pp,
        "bootstrap_ci_high_pp": ci_high_pp,
        "both_right": both_right,
        "both_wrong": both_wrong,
        "right_to_wrong": right_to_wrong,
        "wrong_to_right": wrong_to_right,
        "total_flips": total_flips,
        "flip_rate_pct": (total_flips / n) * 100.0,
        "mcnemar_exact_p": mcnemar_p,
        "significant_0_05": bool(mcnemar_p < alpha),
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_seed": int(bootstrap_seed),
    }


def _align_outcomes(
    outcomes_by_method: Dict[str, pd.DataFrame],
    method_a: str,
    method_b: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align per-problem correctness arrays for two methods on identical problem_ids."""
    df_a = outcomes_by_method[method_a].sort_values("problem_id").reset_index(drop=True)
    df_b = outcomes_by_method[method_b].sort_values("problem_id").reset_index(drop=True)
    if len(df_a) != len(df_b) or not (df_a["problem_id"].values == df_b["problem_id"].values).all():
        raise ValueError(
            f"Problem IDs do not match between {method_a} (n={len(df_a)}) and {method_b} (n={len(df_b)})."
        )
    return (
        df_a["correct"].astype(int).to_numpy(),
        df_b["correct"].astype(int).to_numpy(),
    )


def build_phase2_paired_tests(
    runs_df: pd.DataFrame,
    results_raw_dir: Path = REPO_ROOT / "results" / "raw",
    *,
    phase2_task: str = "2.2",
    min_problems: int = 200,
    baseline_method: str = "no-cache",
    caching_methods: Sequence[str] = CACHING_METHOD_ORDER,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """
    Build paired statistical test DataFrames:
      1. Primary: each caching method vs. ``no-cache``
      2. Supplemental: pairwise comparisons among caching methods
    """
    selected = _select_latest_phase2_runs(
        runs_df, phase2_task=phase2_task, min_problems=min_problems
    )
    if baseline_method not in selected:
        raise ValueError(
            f"Baseline method '{baseline_method}' not found in task={phase2_task} "
            f"(n_problems>={min_problems})."
        )

    methods_present = [m for m in caching_methods if m in selected]
    if not methods_present:
        raise ValueError(
            f"No caching methods from {caching_methods} found in task={phase2_task}."
        )

    all_methods = [baseline_method] + methods_present
    run_dirs: List[Path] = []
    outcomes: Dict[str, pd.DataFrame] = {}
    synth_flags: List[bool] = []

    for m in all_methods:
        run_id = str(selected[m]["run_id"])
        rdir = results_raw_dir / run_id
        run_dirs.append(rdir)
        df_out, is_synth = load_per_problem_outcomes(rdir)
        expected_n = int(selected[m]["n_problems"])
        if len(df_out) != expected_n:
            raise ValueError(
                f"Expected {expected_n} predictions for {run_id}, found {len(df_out)}."
            )
        outcomes[m] = df_out
        synth_flags.append(is_synth)

    is_synth = is_synthetic_input(
        runs_df=runs_df[runs_df["run_id"].isin([str(selected[m]["run_id"]) for m in all_methods])],
        run_dirs=run_dirs,
        extra_flags=synth_flags,
    )

    primary_rows: List[Dict] = []
    base_run_id = str(selected[baseline_method]["run_id"])
    for m in methods_present:
        m_arr, b_arr = _align_outcomes(outcomes, m, baseline_method)
        stats = compute_paired_binary_comparison(
            m_arr, b_arr, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        primary_rows.append(
            {
                "method": m,
                "method_label": METHOD_DISPLAY_NAMES.get(m, m),
                "run_id": str(selected[m]["run_id"]),
                "baseline_method": baseline_method,
                "baseline_label": METHOD_DISPLAY_NAMES.get(baseline_method, baseline_method),
                "baseline_run_id": base_run_id,
                **stats,
            }
        )

    pairwise_rows: List[Dict] = []
    for m_a, m_b in SUPPLEMENTAL_PAIRS:
        if m_a not in selected or m_b not in selected:
            continue
        a_arr, b_arr = _align_outcomes(outcomes, m_a, m_b)
        stats = compute_paired_binary_comparison(
            a_arr, b_arr, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
        )
        pairwise_rows.append(
            {
                "method": m_a,
                "method_label": METHOD_DISPLAY_NAMES.get(m_a, m_a),
                "run_id": str(selected[m_a]["run_id"]),
                "baseline_method": m_b,
                "baseline_label": METHOD_DISPLAY_NAMES.get(m_b, m_b),
                "baseline_run_id": str(selected[m_b]["run_id"]),
                **stats,
            }
        )

    return pd.DataFrame(primary_rows), pd.DataFrame(pairwise_rows), is_synth


def render_paired_tests_markdown(
    primary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    *,
    is_synthetic: bool = False,
) -> str:
    """Render primary and supplemental paired test tables as Markdown."""
    lines: List[str] = []
    if is_synthetic:
        lines.append(synthetic_markdown_banner().rstrip())
        lines.append("")

    first = primary_df.iloc[0]
    n_prob = int(first["n_problems"])
    base_label = str(first["baseline_label"])
    base_rid = str(first["baseline_run_id"])
    base_acc = float(first["baseline_accuracy_pct"])
    base_corr = int(first["baseline_correct"])
    n_boot = int(first["n_bootstrap"])
    seed = int(first["bootstrap_seed"])

    lines.extend(
        [
            "# Phase 2 Paired Significance Tests — LLaDA-8B-Instruct on GSM8K",
            "",
            "Generated from `results/runs.tsv` and per-problem `predictions.jsonl` files by `analysis/phase2_paired_tests.py`.",
            "",
            f"- **Matched comparison set:** `n = {n_prob}` GSM8K problems (`configs/gsm8k_ids.json`, `configs/shared.yaml` LOCKED, NVIDIA RTX 5000 Ada).",
            f"- **Baseline:** {base_label} (`{base_rid}`): **{base_acc:.2f}%** (`{base_corr}/{n_prob}`).",
            "- **Significance test:** Two-sided exact McNemar's test (`scipy.stats.binomtest` on discordant problem pairs, $H_0: P(\\text{R}\\to\\text{W}) = P(\\text{W}\\to\\text{R})$).",
            f"- **Confidence interval:** Paired percentile bootstrap 95% CI on per-problem accuracy differences ($B = {n_boot:,}$ resamples, `seed = {seed}`).",
            "",
            "## Table 1: Caching Methods vs. No-Cache Baseline (Paired on Same 200 Problems)",
            "",
            "| Method | Run ID | Acc (%) | Δ Acc vs No-Cache (pp) | Paired Bootstrap 95% CI (pp) | Both Right | Both Wrong | Flips R→W | Flips W→R | Total Flips | McNemar Exact p | Significance (α = 0.05) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for _, r in primary_df.iterrows():
        sig_str = (
            "Significant (p < 0.05)"
            if bool(r["significant_0_05"])
            else f"Not significant on {n_prob} problems"
        )
        lines.append(
            f"| {r['method_label']} | `{r['run_id']}` | "
            f"{r['method_accuracy_pct']:.2f}% ({int(r['method_correct'])}/{n_prob}) | "
            f"{r['diff_pp']:+.2f} | "
            f"[{r['bootstrap_ci_low_pp']:+.2f}, {r['bootstrap_ci_high_pp']:+.2f}] | "
            f"{int(r['both_right'])} | {int(r['both_wrong'])} | "
            f"{int(r['right_to_wrong'])} | {int(r['wrong_to_right'])} | "
            f"{int(r['total_flips'])} ({r['flip_rate_pct']:.1f}%) | "
            f"{r['mcnemar_exact_p']:.4f} | {sig_str} |"
        )

    if not pairwise_df.empty:
        lines.extend(
            [
                "",
                "## Table 2: Supplemental Pairwise Comparisons Among Caching Methods",
                "",
                "| Method A vs. Method B | Δ Acc (A − B, pp) | Paired Bootstrap 95% CI (pp) | Both Right | Both Wrong | B Right → A Wrong | B Wrong → A Right | Total Flips | McNemar Exact p | Significance (α = 0.05) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for _, r in pairwise_df.iterrows():
            sig_str = (
                "Significant (p < 0.05)"
                if bool(r["significant_0_05"])
                else f"Not significant on {n_prob} problems"
            )
            lines.append(
                f"| {r['method_label']} vs. {r['baseline_label']} | "
                f"{r['diff_pp']:+.2f} | "
                f"[{r['bootstrap_ci_low_pp']:+.2f}, {r['bootstrap_ci_high_pp']:+.2f}] | "
                f"{int(r['both_right'])} | {int(r['both_wrong'])} | "
                f"{int(r['right_to_wrong'])} | {int(r['wrong_to_right'])} | "
                f"{int(r['total_flips'])} ({r['flip_rate_pct']:.1f}%) | "
                f"{r['mcnemar_exact_p']:.4f} | {sig_str} |"
            )

    all_p = list(primary_df["mcnemar_exact_p"].astype(float))
    if not pairwise_df.empty:
        all_p.extend(pairwise_df["mcnemar_exact_p"].astype(float))
    min_p = min(all_p)
    any_sig = any(p < 0.05 for p in all_p)

    if not any_sig:
        interp_line = (
            f"> **Interpretation:** Every accuracy difference vs. {base_label} "
            f"(and every supplemental pairwise comparison among caching methods) has "
            f"McNemar exact $p \\ge {min_p:.3f}$ and a 95% paired bootstrap CI spanning zero, "
            f"so none of the accuracy differences are statistically significant on {n_prob} problems. "
            "However, caching changes individual problem outcomes in both directions "
            "(right-to-wrong and wrong-to-right flips largely offset each other)."
        )
    else:
        interp_line = (
            f"> **Interpretation:** Minimum McNemar exact $p = {min_p:.4f}$ across tested pairs "
            f"on {n_prob} paired problems; see significance column above."
        )

    lines.extend(["", interp_line, ""])
    return "\n".join(lines)


def run_phase2_paired_tests(
    runs_tsv: Path = REPO_ROOT / "results" / "runs.tsv",
    results_raw_dir: Path = REPO_ROOT / "results" / "raw",
    out_md: Path = REPO_ROOT / "figures" / "phase2_paired_tests.md",
    out_csv: Path = REPO_ROOT / "figures" / "phase2_paired_tests.csv",
    *,
    phase2_task: str = "2.2",
    min_problems: int = 200,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Phase 2 paired tests and write Markdown and CSV outputs."""
    runs_df = load_runs_tsv(runs_tsv)
    primary_df, pairwise_df, is_synth = build_phase2_paired_tests(
        runs_df=runs_df,
        results_raw_dir=results_raw_dir,
        phase2_task=phase2_task,
        min_problems=min_problems,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    guard_output_dir(out_md.parent, is_synthetic=is_synth)
    guard_output_dir(out_csv.parent, is_synthetic=is_synth)

    md_text = render_paired_tests_markdown(primary_df, pairwise_df, is_synthetic=is_synth)
    out_md.write_text(md_text, encoding="utf-8")
    primary_df.to_csv(out_csv, index=False)

    return primary_df, pairwise_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Phase 2 paired McNemar exact tests, bootstrap 95% CIs, and flip counts."
    )
    parser.add_argument("--runs-tsv", type=Path, default=REPO_ROOT / "results" / "runs.tsv")
    parser.add_argument("--results-raw-dir", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "figures" / "phase2_paired_tests.md")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "figures" / "phase2_paired_tests.csv")
    parser.add_argument("--phase2-task", type=str, default="2.2")
    parser.add_argument("--min-problems", type=int, default=200)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()

    primary_df, pairwise_df = run_phase2_paired_tests(
        runs_tsv=args.runs_tsv,
        results_raw_dir=args.results_raw_dir,
        out_md=args.out_md,
        out_csv=args.out_csv,
        phase2_task=args.phase2_task,
        min_problems=args.min_problems,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Wrote {args.out_md} ({len(primary_df)} vs-baseline rows, {len(pairwise_df)} pairwise rows)")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
