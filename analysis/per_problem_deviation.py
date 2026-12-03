#!/usr/bin/env python3
"""
Phase 4 (Task 4.2): Per-problem KV deviation for correct vs wrong answers.

Compares per-problem mean KV cache deviation between correctly and incorrectly
answered problems for each caching method, reporting exact sample sizes
(n_correct, n_wrong), non-parametric effect sizes (Cliff's delta), Mann-Whitney U
p-values when group sizes allow, and explicit small-sample caveats.

Optionally performs a baseline-flip stratification (`both_correct`, `flipped_wrong`,
`both_wrong`, `flipped_correct`) when no-cache per-problem outcomes are available.

Produces:
  1. `per_problem_correct_vs_wrong_<metric>.png`: Box + jittered point plots per method.
  2. `per_problem_by_status_<metric>.png`: Method x token status grid.
  3. `per_problem_deviation_table.md` and `.csv`: Full statistics table citing run_ids.
  4. `per_problem_baseline_flips.md` and `.csv` (when baseline outcomes are available).

Example usage (real runs):
    .venv/bin/python analysis/per_problem_deviation.py \
        --runs-tsv results/runs.tsv \
        --raw-dir results/raw \
        --output-dir figures \
        --task 3.2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis.io_utils import (
    ALL_TOKEN_STATUSES,
    DEVIATION_METRICS,
    METRIC_LABELS,
    PRIMARY_TOKEN_STATUSES,
    STATUS_LABELS,
    add_synthetic_watermark,
    display_method_name,
    guard_output_dir,
    is_synthetic_input,
    load_deviation_records,
    load_per_problem_outcomes,
    load_run_metrics,
    load_runs_tsv,
    synthetic_markdown_banner,
)


@dataclass
class PerProblemRun:
    """Loaded per-problem deviation and correctness data for one method run."""

    method: str
    run_id: str
    dataset: str
    per_problem_df: pd.DataFrame  # columns: problem_id, token_status, correct, <metrics>
    outcomes_df: pd.DataFrame     # columns: problem_id, correct


def cliffs_delta(x_wrong: np.ndarray, x_correct: np.ndarray) -> float:
    """
    Compute Cliff's delta effect size in [-1, 1].
    Positive values indicate wrong answers tend to have larger deviation than correct answers.
    """
    if len(x_wrong) == 0 or len(x_correct) == 0:
        return float("nan")
    diff = x_wrong[:, None] - x_correct[None, :]
    greater = np.sum(diff > 0)
    less = np.sum(diff < 0)
    return float((greater - less) / (len(x_wrong) * len(x_correct)))


def compute_per_problem_deviations(
    records_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    statuses: Sequence[str] = ("all", "prompt", "decoded", "masked"),
    metrics: Sequence[str] = ("k_l2_dev", "v_l2_dev", "kv_l2_dev", "k_cos_dev", "v_cos_dev", "kv_cos_dev"),
) -> pd.DataFrame:
    """
    Aggregate deviation records to one row per (problem_id, token_status)
    and inner-join with per-problem correctness outcomes.
    """
    if records_df.empty or outcomes_df.empty:
        return pd.DataFrame(columns=["problem_id", "token_status", "correct", *metrics])

    sub = records_df[records_df["token_status"].isin(statuses)]
    avail_metrics = [m for m in metrics if m in sub.columns]
    agg = (
        sub.groupby(["problem_id", "token_status"], as_index=False)[avail_metrics]
        .mean()
    )
    merged = agg.merge(outcomes_df[["problem_id", "correct"]], on="problem_id", how="inner")
    merged["correct"] = merged["correct"].astype(bool)
    return merged


def _group_stats(vals: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (mean, std, median, iqr) for a 1D finite numpy array."""
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    med_v = float(np.median(vals))
    q75, q25 = np.percentile(vals, [75, 25])
    return mean_v, std_v, med_v, float(q75 - q25)


def compare_correct_vs_wrong(
    per_problem_df: pd.DataFrame,
    method: str,
    run_id: str,
    statuses: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    """
    Compare per-problem deviation between correct and wrong answers across
    token statuses and metrics, reporting sample sizes and conservative caveats.
    """
    rows: List[Dict] = []
    for status in statuses:
        sub = per_problem_df[per_problem_df["token_status"] == status]
        if sub.empty:
            continue
        for metric in metrics:
            if metric not in sub.columns:
                continue
            valid = sub.dropna(subset=[metric])
            c_vals = valid.loc[valid["correct"], metric].to_numpy(dtype=float)
            w_vals = valid.loc[~valid["correct"], metric].to_numpy(dtype=float)
            n_c = int(len(c_vals))
            n_w = int(len(w_vals))

            c_mean, c_std, c_med, c_iqr = _group_stats(c_vals)
            w_mean, w_std, w_med, w_iqr = _group_stats(w_vals)

            diff_mean = w_mean - c_mean if (n_c > 0 and n_w > 0) else float("nan")
            diff_med = w_med - c_med if (n_c > 0 and n_w > 0) else float("nan")
            delta = cliffs_delta(w_vals, c_vals) if (n_c > 0 and n_w > 0) else float("nan")

            if n_c >= 2 and n_w >= 2:
                mw = stats.mannwhitneyu(w_vals, c_vals, alternative="two-sided")
                mw_u = float(mw.statistic)
                mw_p = float(mw.pvalue)
            else:
                mw_u = float("nan")
                mw_p = float("nan")

            if n_c == 0 or n_w == 0:
                note = "Single outcome group; comparison unavailable"
            elif min(n_c, n_w) < 10:
                note = f"Small group size (min n={min(n_c, n_w)} < 10); descriptive only — do not overclaim"
            else:
                note = "Observational comparison only (not causal)"

            rows.append({
                "method": method,
                "display_method": display_method_name(method),
                "run_id": run_id,
                "token_status": status,
                "metric": metric,
                "n_correct": n_c,
                "n_wrong": n_w,
                "n_total": n_c + n_w,
                "correct_mean": c_mean,
                "correct_std": c_std,
                "correct_median": c_med,
                "correct_iqr": c_iqr,
                "wrong_mean": w_mean,
                "wrong_std": w_std,
                "wrong_median": w_med,
                "wrong_iqr": w_iqr,
                "diff_mean_wrong_minus_correct": diff_mean,
                "diff_median_wrong_minus_correct": diff_med,
                "cliffs_delta": delta,
                "mannwhitney_u": mw_u,
                "mannwhitney_p": mw_p,
                "sample_size_note": note,
            })

    return pd.DataFrame(rows)


def compare_baseline_flips(
    method_runs: Sequence[PerProblemRun],
    baseline_outcomes: pd.DataFrame,
    baseline_run_id: str,
    metrics: Sequence[str] = ("kv_l2_dev", "kv_cos_dev"),
    status: str = "all",
) -> pd.DataFrame:
    """
    Stratify problems by (baseline_correct, method_correct):
      - both_correct (T, T)
      - flipped_wrong (T, F)
      - both_wrong (F, F)
      - flipped_correct (F, T)
    """
    base = baseline_outcomes[["problem_id", "correct"]].rename(columns={"correct": "baseline_correct"})
    bucket_order = ("both_correct", "flipped_wrong", "both_wrong", "flipped_correct")

    rows: List[Dict] = []
    for mrun in method_runs:
        sub = mrun.per_problem_df[mrun.per_problem_df["token_status"] == status]
        if sub.empty:
            continue
        merged = sub.merge(base, on="problem_id", how="inner")
        if merged.empty:
            continue

        def classify(r) -> str:
            if r["baseline_correct"] and r["correct"]:
                return "both_correct"
            if r["baseline_correct"] and not r["correct"]:
                return "flipped_wrong"
            if not r["baseline_correct"] and not r["correct"]:
                return "both_wrong"
            return "flipped_correct"

        merged["outcome_bucket"] = merged.apply(classify, axis=1)

        for bucket in bucket_order:
            bsub = merged[merged["outcome_bucket"] == bucket]
            row: Dict = {
                "method": mrun.method,
                "display_method": display_method_name(mrun.method),
                "run_id": mrun.run_id,
                "baseline_run_id": baseline_run_id,
                "token_status": status,
                "outcome_bucket": bucket,
                "n_problems": int(len(bsub)),
            }
            for m in metrics:
                if m in bsub.columns and len(bsub) > 0:
                    vals = bsub[m].dropna().to_numpy(dtype=float)
                    mean_v, std_v, med_v, _ = _group_stats(vals)
                    row[f"{m}_mean"] = mean_v
                    row[f"{m}_std"] = std_v
                    row[f"{m}_median"] = med_v
                else:
                    row[f"{m}_mean"] = float("nan")
                    row[f"{m}_std"] = float("nan")
                    row[f"{m}_median"] = float("nan")
            rows.append(row)

    return pd.DataFrame(rows)


def _draw_correct_vs_wrong_panel(
    ax,
    sub_df: pd.DataFrame,
    metric: str,
    title: str,
    rng: np.random.Generator,
) -> None:
    """Draw boxplot + jittered individual problem points for Correct vs Wrong on one axis."""
    valid = sub_df.dropna(subset=[metric])
    c_vals = valid.loc[valid["correct"], metric].to_numpy(dtype=float)
    w_vals = valid.loc[~valid["correct"], metric].to_numpy(dtype=float)
    n_c, n_w = len(c_vals), len(w_vals)

    groups = []
    positions = []
    colors = []
    labels = []

    if n_c > 0:
        groups.append(c_vals)
        positions.append(1)
        colors.append("#2ca02c")
        labels.append(f"Correct\n(n={n_c})")
    else:
        labels.append("Correct\n(n=0)")
        positions.append(1)
        groups.append(np.array([], dtype=float))
        colors.append("#2ca02c")

    if n_w > 0:
        groups.append(w_vals)
        positions.append(2)
        colors.append("#d62728")
        labels.append(f"Wrong\n(n={n_w})")
    else:
        labels.append("Wrong\n(n=0)")
        positions.append(2)
        groups.append(np.array([], dtype=float))
        colors.append("#d62728")

    # Draw boxplots only for non-empty groups
    non_empty_data = [g for g in groups if len(g) > 0]
    non_empty_pos = [p for g, p in zip(groups, positions) if len(g) > 0]
    non_empty_colors = [c for g, c in zip(groups, colors) if len(g) > 0]

    if non_empty_data:
        bp = ax.boxplot(
            non_empty_data,
            positions=non_empty_pos,
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for patch, color in zip(bp["boxes"], non_empty_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.28)
            patch.set_edgecolor(color)

    for g, pos, color in zip(groups, positions, colors):
        if len(g) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(g))
        ax.scatter(
            np.full(len(g), pos, dtype=float) + jitter,
            g,
            color=color,
            alpha=0.82,
            s=26,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlim(0.45, 2.55)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Annotate effect size & p-value conservatively
    if n_c >= 2 and n_w >= 2:
        mw_p = float(stats.mannwhitneyu(w_vals, c_vals, alternative="two-sided").pvalue)
        delta = cliffs_delta(w_vals, c_vals)
        caveat = " (small n)" if min(n_c, n_w) < 10 else ""
        stat_text = f"Cliff's δ={delta:+.2f}, p={mw_p:.3f}{caveat}"
    elif n_c > 0 and n_w > 0:
        delta = cliffs_delta(w_vals, c_vals)
        stat_text = f"Cliff's δ={delta:+.2f}, p=N/A (small n)"
    else:
        stat_text = "Single outcome group"

    ax.set_title(f"{title}\n{stat_text}", fontsize=9.2, fontweight="bold")


def plot_correct_vs_wrong_by_method(
    method_runs: Sequence[PerProblemRun],
    metric: str,
    output_path: Path,
    *,
    status: str = "all",
    is_synthetic: bool = False,
) -> Path:
    """One panel per method comparing per-problem deviation for correct vs wrong answers."""
    n_methods = len(method_runs)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.2 * n_methods, 4.4), squeeze=False, sharey=True)
    rng = np.random.default_rng(0)

    for idx, mrun in enumerate(method_runs):
        ax = axes[0, idx]
        sub = mrun.per_problem_df[mrun.per_problem_df["token_status"] == status]
        _draw_correct_vs_wrong_panel(
            ax,
            sub,
            metric=metric,
            title=f"{display_method_name(mrun.method)}",
            rng=rng,
        )
        if idx == 0:
            ax.set_ylabel(f"Per-Problem Mean {METRIC_LABELS.get(metric, metric)}", fontsize=9)

    top_margin = 0.78 if is_synthetic else 0.84
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=top_margin, wspace=0.16)
    fig.suptitle(
        f"Per-Problem {METRIC_LABELS.get(metric, metric)}: Correct vs Wrong ({STATUS_LABELS.get(status, status)})",
        fontsize=11,
        fontweight="bold",
        y=0.92 if is_synthetic else 0.96,
    )
    citations = " | ".join(f"{display_method_name(m.method)}: {m.run_id}" for m in method_runs)
    fig.text(0.5, 0.02, f"Runs — {citations}", ha="center", va="bottom", fontsize=8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_correct_vs_wrong_by_status(
    method_runs: Sequence[PerProblemRun],
    metric: str,
    statuses: Sequence[str],
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Grid (methods x token statuses) comparing per-problem deviation for correct vs wrong."""
    n_rows = len(method_runs)
    n_cols = len(statuses)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.8 * n_cols, 3.4 * n_rows + 0.9),
        squeeze=False,
        sharey="row",
    )
    rng = np.random.default_rng(0)

    for r_idx, mrun in enumerate(method_runs):
        for c_idx, st in enumerate(statuses):
            ax = axes[r_idx, c_idx]
            sub = mrun.per_problem_df[mrun.per_problem_df["token_status"] == st]
            header = f"{display_method_name(mrun.method)} — {STATUS_LABELS.get(st, st)}"
            _draw_correct_vs_wrong_panel(ax, sub, metric=metric, title=header, rng=rng)
            if c_idx == 0:
                ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8.5)

    top_margin = 0.87 if is_synthetic else 0.91
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=top_margin, wspace=0.18, hspace=0.45)
    fig.suptitle(
        f"Per-Problem {METRIC_LABELS.get(metric, metric)} by Method and Token Status (Correct vs Wrong)",
        fontsize=11.5,
        fontweight="bold",
        y=0.95 if is_synthetic else 0.97,
    )
    citations = " | ".join(f"{display_method_name(m.method)}: {m.run_id}" for m in method_runs)
    fig.text(0.5, 0.015, f"Runs — {citations}", ha="center", va="bottom", fontsize=7.8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def write_per_problem_markdown(
    summary_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Write Task 4.2 Markdown summary table reporting sample sizes and conservative caveats."""
    lines: List[str] = []
    if is_synthetic:
        lines.append(synthetic_markdown_banner())

    lines.append("# Per-Problem KV Deviation: Correct vs Wrong Answers (Phase 4.2)\n\n")
    lines.append(
        "| Method | Run ID | Status | Metric | n_correct | n_wrong | "
        "Correct Mean ± SD (Med) | Wrong Mean ± SD (Med) | "
        "Diff (W − C) | Cliff's δ | Mann-Whitney p | Note |\n"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n")

    def fmt_group(mean_v: float, std_v: float, med_v: float, n: int) -> str:
        if n == 0 or pd.isna(mean_v):
            return "N/A"
        return f"{mean_v:.4f} ± {std_v:.4f} ({med_v:.4f})"

    for _, r in summary_df.iterrows():
        diff_s = f"{r['diff_mean_wrong_minus_correct']:+.4f}" if pd.notna(r["diff_mean_wrong_minus_correct"]) else "N/A"
        delta_s = f"{r['cliffs_delta']:+.3f}" if pd.notna(r["cliffs_delta"]) else "N/A"
        p_s = f"{r['mannwhitney_p']:.4f}" if pd.notna(r["mannwhitney_p"]) else "N/A"
        lines.append(
            f"| {r['display_method']} | `{r['run_id']}` | {r['token_status']} | `{r['metric']}` | "
            f"{int(r['n_correct'])} | {int(r['n_wrong'])} | "
            f"{fmt_group(r['correct_mean'], r['correct_std'], r['correct_median'], int(r['n_correct']))} | "
            f"{fmt_group(r['wrong_mean'], r['wrong_std'], r['wrong_median'], int(r['n_wrong']))} | "
            f"{diff_s} | {delta_s} | {p_s} | {r['sample_size_note']} |\n"
        )

    lines.append(
        "\n_Interpretation note:_ Per-problem comparisons on a small deviation subset "
        "(e.g., 30 problems) are exploratory. A difference between correct and wrong answers "
        "can be confounded by problem difficulty or response length and does not by itself "
        "establish causation.\n"
    )

    output_path.write_text("".join(lines), encoding="utf-8")
    return output_path


def write_baseline_flips_markdown(
    flips_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Write Markdown table for baseline-flip stratification (both_correct vs flipped_wrong, etc.)."""
    lines: List[str] = []
    if is_synthetic:
        lines.append(synthetic_markdown_banner())

    lines.append("# Per-Problem KV Deviation Stratified by Outcome vs No-Cache Baseline (Phase 4.2)\n\n")
    lines.append(
        "| Method | Run ID | Baseline Run ID | Bucket | n | "
        "KV Rel-L2 Mean ± SD (Med) | KV Cos Dist Mean ± SD (Med) |\n"
    )
    lines.append("|---|---|---|---|---:|---:|---:|\n")

    for _, r in flips_df.iterrows():
        n = int(r["n_problems"])
        l2_s = f"{r['kv_l2_dev_mean']:.4f} ± {r['kv_l2_dev_std']:.4f} ({r['kv_l2_dev_median']:.4f})" if n > 0 and pd.notna(r["kv_l2_dev_mean"]) else "N/A"
        cos_s = f"{r['kv_cos_dev_mean']:.4f} ± {r['kv_cos_dev_std']:.4f} ({r['kv_cos_dev_median']:.4f})" if n > 0 and pd.notna(r["kv_cos_dev_mean"]) else "N/A"
        lines.append(
            f"| {r['display_method']} | `{r['run_id']}` | `{r['baseline_run_id']}` | "
            f"{r['outcome_bucket']} | {n} | {l2_s} | {cos_s} |\n"
        )

    lines.append(
        "\n_Notes:_ `flipped_wrong` denotes problems answered correctly by no-cache and "
        "incorrectly by the caching method. Bucket sizes are typically small; treat as descriptive.\n"
    )
    output_path.write_text("".join(lines), encoding="utf-8")
    return output_path


def run_per_problem_deviation(
    runs_tsv: Path | str,
    raw_dir: Path | str,
    output_dir: Path | str,
    *,
    task: Optional[str] = "3.2",
    dataset: Optional[str] = None,
    run_ids: Optional[Sequence[str]] = None,
    baseline_method: str = "no-cache",
    metrics: Sequence[str] = ("kv_l2_dev", "kv_cos_dev", "k_l2_dev", "v_l2_dev"),
    statuses: Sequence[str] = ("all", "prompt", "decoded", "masked"),
    include_nocache: bool = False,
) -> Dict[str, List[Path]]:
    """Run Task 4.2 per-problem deviation analysis and write figures and tables."""
    runs_df = load_runs_tsv(
        runs_tsv,
        status_filter="ok",
        task_filter=None if run_ids else task,
        dataset_filter=dataset,
        run_ids=run_ids,
    )
    if runs_df.empty:
        raise ValueError(f"No matching status='ok' runs found in {runs_tsv} (task={task}, dataset={dataset}, run_ids={run_ids})")

    raw_base = Path(raw_dir)
    base_canon = baseline_method.strip().lower().replace("_", "-")

    method_runs: List[PerProblemRun] = []
    baseline_outcomes: Optional[pd.DataFrame] = None
    baseline_run_id: Optional[str] = None
    inspected_dirs: List[Path] = []
    metrics_jsons: List[Dict] = []
    extra_synth_flags: List[bool] = []

    for _, row in runs_df.iterrows():
        run_id = str(row["run_id"])
        method = str(row["method"])
        canon = method.strip().lower().replace("_", "-")
        rdir = raw_base / run_id
        inspected_dirs.append(rdir)
        metrics_jsons.append(load_run_metrics(rdir))

        outcomes_df, out_synth = load_per_problem_outcomes(rdir)
        extra_synth_flags.append(out_synth)

        if canon == base_canon:
            baseline_outcomes = outcomes_df
            baseline_run_id = run_id
            if not include_nocache:
                continue

        records_df = load_deviation_records(rdir)
        pp_df = compute_per_problem_deviations(
            records_df,
            outcomes_df,
            statuses=statuses,
            metrics=tuple(set(metrics) | {"kv_l2_dev", "kv_cos_dev"}),
        )
        method_runs.append(
            PerProblemRun(
                method=method,
                run_id=run_id,
                dataset=str(row["dataset"]),
                per_problem_df=pp_df,
                outcomes_df=outcomes_df,
            )
        )

    if not method_runs:
        raise ValueError("No caching method runs available for per-problem comparison.")

    synthetic = is_synthetic_input(
        runs_df=runs_df,
        run_dirs=inspected_dirs,
        metrics_list=metrics_jsons,
        extra_flags=extra_synth_flags,
    )
    out_dir = guard_output_dir(output_dir, is_synthetic=synthetic)

    generated: Dict[str, List[Path]] = {"figures": [], "tables": []}

    summary_parts: List[pd.DataFrame] = []
    for mrun in method_runs:
        summary_parts.append(
            compare_correct_vs_wrong(
                mrun.per_problem_df,
                method=mrun.method,
                run_id=mrun.run_id,
                statuses=statuses,
                metrics=metrics,
            )
        )
    summary_df = pd.concat(summary_parts, ignore_index=True)

    primary_plot_status = "all" if "all" in statuses else statuses[0]
    grid_statuses = [s for s in PRIMARY_TOKEN_STATUSES if s in statuses]

    for metric in metrics:
        generated["figures"].append(
            plot_correct_vs_wrong_by_method(
                method_runs,
                metric=metric,
                output_path=out_dir / f"per_problem_correct_vs_wrong_{metric}.png",
                status=primary_plot_status,
                is_synthetic=synthetic,
            )
        )
        if grid_statuses:
            generated["figures"].append(
                plot_correct_vs_wrong_by_status(
                    method_runs,
                    metric=metric,
                    statuses=grid_statuses,
                    output_path=out_dir / f"per_problem_by_status_{metric}.png",
                    is_synthetic=synthetic,
                )
            )

    csv_path = out_dir / "per_problem_deviation_table.csv"
    summary_df.to_csv(csv_path, index=False)
    generated["tables"].append(csv_path)

    md_path = write_per_problem_markdown(
        summary_df,
        out_dir / "per_problem_deviation_table.md",
        is_synthetic=synthetic,
    )
    generated["tables"].append(md_path)

    if baseline_outcomes is not None and baseline_run_id is not None:
        flips_df = compare_baseline_flips(
            method_runs,
            baseline_outcomes=baseline_outcomes,
            baseline_run_id=baseline_run_id,
            status=primary_plot_status,
        )
        if not flips_df.empty:
            flips_csv = out_dir / "per_problem_baseline_flips.csv"
            flips_df.to_csv(flips_csv, index=False)
            generated["tables"].append(flips_csv)

            flips_md = write_baseline_flips_markdown(
                flips_df,
                out_dir / "per_problem_baseline_flips.md",
                is_synthetic=synthetic,
            )
            generated["tables"].append(flips_md)

    return generated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.2: Compare per-problem KV deviation for correct vs wrong answers."
    )
    parser.add_argument("--runs-tsv", type=Path, default=Path("results/runs.tsv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--task", type=str, default="3.2", help="Task ID in runs.tsv (default: 3.2)")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset filter (e.g., gsm8k)")
    parser.add_argument("--run-ids", nargs="+", default=None, help="Explicit run_ids (overrides --task)")
    parser.add_argument("--baseline-method", type=str, default="no-cache", help="Baseline method name for flip analysis")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["kv_l2_dev", "kv_cos_dev", "k_l2_dev", "v_l2_dev"],
        choices=list(DEVIATION_METRICS) + ["kv_l2_dev", "kv_cos_dev"],
        help="Deviation metrics to compare",
    )
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=["all", "prompt", "decoded", "masked"],
        choices=list(ALL_TOKEN_STATUSES),
        help="Token statuses to analyze",
    )
    parser.add_argument(
        "--include-nocache",
        action="store_true",
        help="Include no-cache baseline panel in correct vs wrong plots",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    outputs = run_per_problem_deviation(
        runs_tsv=args.runs_tsv,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        task=args.task,
        dataset=args.dataset,
        run_ids=args.run_ids,
        baseline_method=args.baseline_method,
        metrics=args.metrics,
        statuses=args.statuses,
        include_nocache=args.include_nocache,
    )
    print(f"Generated {len(outputs['figures'])} figures and {len(outputs['tables'])} tables in {args.output_dir}")


if __name__ == "__main__":
    main()
