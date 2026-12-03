#!/usr/bin/env python3
"""
Phase 3 (Task 3.3): KV cache deviation plots and summary tables.

Reads deviation records from `results/raw/<run_id>/deviation_records.jsonl`
(indexed by `results/runs.tsv`) and produces:
  1. Layer x Step heatmaps per method and token status (grid & per-method views).
  2. Line plots by token status across denoising steps and transformer layers.
  3. Cross-method comparison line plots by token status.
  4. Summary tables (`deviation_summary.csv` and `deviation_summary.md`) citing run_ids.

Example usage (real runs):
    .venv/bin/python analysis/deviation_plots.py \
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

from analysis.io_utils import (
    ALL_TOKEN_STATUSES,
    DEVIATION_METRICS,
    METRIC_LABELS,
    PRIMARY_TOKEN_STATUSES,
    STATUS_COLORS,
    STATUS_LABELS,
    add_synthetic_watermark,
    display_method_name,
    guard_output_dir,
    is_synthetic_input,
    load_deviation_records,
    load_run_metrics,
    load_runs_tsv,
    method_color,
    slugify,
    synthetic_markdown_banner,
)


@dataclass
class MethodDeviationRun:
    """Loaded deviation data for a single method run."""

    method: str
    run_id: str
    dataset: str
    n_problems: int
    records: pd.DataFrame
    metrics_json: Dict


def _compute_tick_positions(values: Sequence[int], max_ticks: int = 8) -> Tuple[List[int], List[str]]:
    """Select evenly spaced integer tick positions so large grids stay readable."""
    n = len(values)
    if n == 0:
        return [], []
    if n <= max_ticks:
        idx = list(range(n))
    else:
        idx = np.linspace(0, n - 1, max_ticks, dtype=int).tolist()
        idx = sorted(set(idx))
    labels = [str(values[i]) for i in idx]
    return idx, labels


def compute_layer_step_grid(
    records_df: pd.DataFrame,
    metric: str,
    token_status: str,
    *,
    all_layers: Optional[Sequence[int]] = None,
    all_steps: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """
    Compute the mean (layer x step) deviation grid across problems for a metric
    and token status. Missing (layer, step) pairs remain NaN.
    """
    layers = sorted(all_layers) if all_layers is not None else sorted(records_df["layer"].unique().tolist())
    steps = sorted(all_steps) if all_steps is not None else sorted(records_df["step"].unique().tolist())

    sub = records_df[records_df["token_status"] == token_status]
    if sub.empty:
        return pd.DataFrame(np.nan, index=layers, columns=steps, dtype=float)

    grouped = sub.groupby(["layer", "step"], as_index=False)[metric].mean()
    grid = grouped.pivot(index="layer", columns="step", values=metric)
    grid = grid.reindex(index=layers, columns=steps)
    return grid


def compute_step_trajectories(
    records_df: pd.DataFrame,
    metric: str,
    statuses: Sequence[str],
) -> pd.DataFrame:
    """
    Compute mean, std, and SEM across problems per (token_status, step).
    First averages over layers within each problem so SEM reflects inter-problem variance.
    """
    sub = records_df[records_df["token_status"].isin(statuses)]
    if sub.empty:
        return pd.DataFrame(columns=["token_status", "step", "mean", "std", "sem", "n_problems"])

    per_prob = (
        sub.groupby(["problem_id", "token_status", "step"], as_index=False)[metric]
        .mean()
    )
    agg = (
        per_prob.groupby(["token_status", "step"], as_index=False)[metric]
        .agg(mean="mean", std="std", n_problems="count")
    )
    agg["std"] = agg["std"].fillna(0.0)
    agg["sem"] = agg["std"] / np.sqrt(agg["n_problems"].clip(lower=1))
    return agg.sort_values(["token_status", "step"]).reset_index(drop=True)


def compute_layer_profiles(
    records_df: pd.DataFrame,
    metric: str,
    statuses: Sequence[str],
) -> pd.DataFrame:
    """
    Compute mean, std, and SEM across problems per (token_status, layer).
    First averages over steps within each problem so SEM reflects inter-problem variance.
    """
    sub = records_df[records_df["token_status"].isin(statuses)]
    if sub.empty:
        return pd.DataFrame(columns=["token_status", "layer", "mean", "std", "sem", "n_problems"])

    per_prob = (
        sub.groupby(["problem_id", "token_status", "layer"], as_index=False)[metric]
        .mean()
    )
    agg = (
        per_prob.groupby(["token_status", "layer"], as_index=False)[metric]
        .agg(mean="mean", std="std", n_problems="count")
    )
    agg["std"] = agg["std"].fillna(0.0)
    agg["sem"] = agg["std"] / np.sqrt(agg["n_problems"].clip(lower=1))
    return agg.sort_values(["token_status", "layer"]).reset_index(drop=True)


def summarize_deviations(
    method_runs: Sequence[MethodDeviationRun],
    metrics: Sequence[str] = DEVIATION_METRICS,
    statuses: Sequence[str] = ALL_TOKEN_STATUSES,
) -> pd.DataFrame:
    """Summarize mean, std (across problems), median, and max deviation per method and status."""
    rows: List[Dict] = []
    for mrun in method_runs:
        df = mrun.records
        for status in statuses:
            sub = df[df["token_status"] == status]
            if sub.empty:
                continue
            per_prob = sub.groupby("problem_id", as_index=False)[list(metrics)].mean()
            row: Dict = {
                "method": mrun.method,
                "display_method": display_method_name(mrun.method),
                "run_id": mrun.run_id,
                "dataset": mrun.dataset,
                "token_status": status,
                "n_problems": int(per_prob["problem_id"].nunique()),
            }
            for metric in metrics:
                vals = per_prob[metric].dropna()
                row[f"{metric}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
                row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f"{metric}_median"] = float(vals.median()) if len(vals) > 0 else np.nan
                row[f"{metric}_max"] = float(sub[metric].max()) if not sub[metric].isna().all() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _format_run_citation(method_runs: Sequence[MethodDeviationRun]) -> str:
    parts = [f"{display_method_name(m.method)}: {m.run_id} (n={m.n_problems})" for m in method_runs]
    return "Runs — " + " | ".join(parts)


def plot_method_status_heatmaps(
    method_runs: Sequence[MethodDeviationRun],
    metric: str,
    statuses: Sequence[str],
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Plot a (methods x token_statuses) grid of Layer x Step heatmaps with shared color scale."""
    n_rows = len(method_runs)
    n_cols = len(statuses)
    if n_rows == 0 or n_cols == 0:
        raise ValueError("Need at least one method run and one token status to plot heatmaps.")

    grids: Dict[Tuple[int, int], pd.DataFrame] = {}
    vmax = 0.0
    for r_idx, mrun in enumerate(method_runs):
        all_layers = sorted(mrun.records["layer"].unique().tolist())
        all_steps = sorted(mrun.records["step"].unique().tolist())
        for c_idx, status in enumerate(statuses):
            grid = compute_layer_step_grid(
                mrun.records,
                metric,
                status,
                all_layers=all_layers,
                all_steps=all_steps,
            )
            grids[(r_idx, c_idx)] = grid
            arr = grid.to_numpy(dtype=float)
            if np.isfinite(arr).any():
                vmax = max(vmax, float(np.nanmax(arr)))

    if vmax <= 0.0:
        vmax = 1e-6

    cmap = plt.get_cmap("magma").with_extremes(bad="#e6e6e6")

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols + 1.0, 3.0 * n_rows + 1.2),
        squeeze=False,
        constrained_layout=False,
    )

    last_im = None
    for r_idx, mrun in enumerate(method_runs):
        for c_idx, status in enumerate(statuses):
            ax = axes[r_idx, c_idx]
            grid = grids[(r_idx, c_idx)]
            data = np.ma.masked_invalid(grid.to_numpy(dtype=float))
            last_im = ax.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
                interpolation="nearest",
            )
            if r_idx == 0:
                ax.set_title(STATUS_LABELS.get(status, status), fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{display_method_name(mrun.method)}\nLayer", fontsize=10)
            if r_idx == n_rows - 1:
                ax.set_xlabel("Denoising Step", fontsize=10)

            x_pos, x_lbl = _compute_tick_positions(grid.columns.tolist(), max_ticks=6)
            y_pos, y_lbl = _compute_tick_positions(grid.index.tolist(), max_ticks=6)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_lbl, fontsize=8)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(y_lbl, fontsize=8)

    top_margin = 0.88 if is_synthetic else 0.92
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.12, top=top_margin, wspace=0.22, hspace=0.28)
    cbar_ax = fig.add_axes([0.90, 0.14, 0.02, top_margin - 0.16])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(METRIC_LABELS.get(metric, metric), fontsize=10)

    fig.suptitle(
        f"Layer × Step {METRIC_LABELS.get(metric, metric)} by Method and Token Status",
        fontsize=12,
        fontweight="bold",
        y=0.955 if is_synthetic else 0.975,
    )
    fig.text(0.5, 0.02, _format_run_citation(method_runs), ha="center", va="bottom", fontsize=8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_per_method_heatmaps(
    mrun: MethodDeviationRun,
    metric: str,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Plot Layer x Step heatmaps for all available non-aggregate statuses of one method."""
    preferred = [s for s in ("prompt", "decoded", "masked", "masked_in_block", "masked_future") if s in set(mrun.records["token_status"].unique())]
    if not preferred:
        preferred = sorted(mrun.records["token_status"].unique().tolist())

    all_layers = sorted(mrun.records["layer"].unique().tolist())
    all_steps = sorted(mrun.records["step"].unique().tolist())

    grids = [
        compute_layer_step_grid(mrun.records, metric, s, all_layers=all_layers, all_steps=all_steps)
        for s in preferred
    ]
    vmax = max(
        (float(np.nanmax(g.to_numpy(dtype=float))) for g in grids if np.isfinite(g.to_numpy(dtype=float)).any()),
        default=1e-6,
    )
    if vmax <= 0.0:
        vmax = 1e-6

    cmap = plt.get_cmap("magma").with_extremes(bad="#e6e6e6")

    n_cols = len(preferred)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols + 1.0, 3.8), squeeze=False)

    last_im = None
    for idx, (status, grid) in enumerate(zip(preferred, grids)):
        ax = axes[0, idx]
        data = np.ma.masked_invalid(grid.to_numpy(dtype=float))
        last_im = ax.imshow(
            data,
            aspect="auto",
            origin="lower",
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(STATUS_LABELS.get(status, status), fontsize=10, fontweight="bold")
        ax.set_xlabel("Denoising Step", fontsize=9)
        if idx == 0:
            ax.set_ylabel("Layer", fontsize=9)

        x_pos, x_lbl = _compute_tick_positions(grid.columns.tolist(), max_ticks=6)
        y_pos, y_lbl = _compute_tick_positions(grid.index.tolist(), max_ticks=6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl, fontsize=8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_lbl, fontsize=8)

    top_margin = 0.80 if is_synthetic else 0.85
    fig.subplots_adjust(left=0.07, right=0.89, bottom=0.18, top=top_margin, wspace=0.22)
    cbar_ax = fig.add_axes([0.91, 0.18, 0.018, top_margin - 0.18])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(METRIC_LABELS.get(metric, metric), fontsize=9)

    fig.suptitle(
        f"{display_method_name(mrun.method)}: Layer × Step {METRIC_LABELS.get(metric, metric)}",
        fontsize=11,
        fontweight="bold",
        y=0.92 if is_synthetic else 0.96,
    )
    fig.text(
        0.5,
        0.02,
        f"Run: {mrun.run_id} (dataset={mrun.dataset}, n={mrun.n_problems})",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_step_line_plots(
    method_runs: Sequence[MethodDeviationRun],
    metric: str,
    statuses: Sequence[str],
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Line plots of mean deviation (+/- 1 SEM across problems) vs denoising step by token status."""
    n_methods = len(method_runs)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.6 * n_methods, 4.0), squeeze=False, sharey=True)

    for idx, mrun in enumerate(method_runs):
        ax = axes[0, idx]
        traj = compute_step_trajectories(mrun.records, metric, statuses)
        for status in statuses:
            sub = traj[traj["token_status"] == status]
            if sub.empty:
                continue
            color = STATUS_COLORS.get(status, None)
            ax.plot(
                sub["step"],
                sub["mean"],
                label=STATUS_LABELS.get(status, status),
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=3.0 if len(sub) <= 32 else 0.0,
            )
            ax.fill_between(
                sub["step"],
                np.maximum(0.0, sub["mean"] - sub["sem"]),
                sub["mean"] + sub["sem"],
                color=color,
                alpha=0.18,
            )
        ax.set_title(f"{display_method_name(mrun.method)} (n={mrun.n_problems})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Denoising Step", fontsize=9)
        if idx == 0:
            ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, frameon=True)

    top_margin = 0.80 if is_synthetic else 0.86
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=top_margin, wspace=0.12)
    fig.suptitle(
        f"{METRIC_LABELS.get(metric, metric)} Across Denoising Steps by Token Status (Mean ± SEM)",
        fontsize=11,
        fontweight="bold",
        y=0.92 if is_synthetic else 0.96,
    )
    fig.text(0.5, 0.02, _format_run_citation(method_runs), ha="center", va="bottom", fontsize=8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_layer_line_plots(
    method_runs: Sequence[MethodDeviationRun],
    metric: str,
    statuses: Sequence[str],
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Line plots of mean deviation (+/- 1 SEM across problems) vs transformer layer by token status."""
    n_methods = len(method_runs)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.6 * n_methods, 4.0), squeeze=False, sharey=True)

    for idx, mrun in enumerate(method_runs):
        ax = axes[0, idx]
        prof = compute_layer_profiles(mrun.records, metric, statuses)
        for status in statuses:
            sub = prof[prof["token_status"] == status]
            if sub.empty:
                continue
            color = STATUS_COLORS.get(status, None)
            ax.plot(
                sub["layer"],
                sub["mean"],
                label=STATUS_LABELS.get(status, status),
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=3.5 if len(sub) <= 32 else 0.0,
            )
            ax.fill_between(
                sub["layer"],
                np.maximum(0.0, sub["mean"] - sub["sem"]),
                sub["mean"] + sub["sem"],
                color=color,
                alpha=0.18,
            )
        ax.set_title(f"{display_method_name(mrun.method)} (n={mrun.n_problems})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Transformer Layer", fontsize=9)
        if idx == 0:
            ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, frameon=True)

    top_margin = 0.80 if is_synthetic else 0.86
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=top_margin, wspace=0.12)
    fig.suptitle(
        f"{METRIC_LABELS.get(metric, metric)} Across Layers by Token Status (Mean ± SEM)",
        fontsize=11,
        fontweight="bold",
        y=0.92 if is_synthetic else 0.96,
    )
    fig.text(0.5, 0.02, _format_run_citation(method_runs), ha="center", va="bottom", fontsize=8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_cross_method_lines(
    method_runs: Sequence[MethodDeviationRun],
    metric: str,
    statuses: Sequence[str],
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Overlay methods directly per token status (top row: vs step, bottom row: vs layer)."""
    n_cols = len(statuses)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 6.8), squeeze=False, sharey="row")

    for c_idx, status in enumerate(statuses):
        ax_step = axes[0, c_idx]
        ax_layer = axes[1, c_idx]

        for m_idx, mrun in enumerate(method_runs):
            color = method_color(mrun.method, m_idx)
            label = display_method_name(mrun.method)

            traj = compute_step_trajectories(mrun.records, metric, [status])
            if not traj.empty:
                ax_step.plot(traj["step"], traj["mean"], label=label, color=color, linewidth=2.0)
                ax_step.fill_between(
                    traj["step"],
                    np.maximum(0.0, traj["mean"] - traj["sem"]),
                    traj["mean"] + traj["sem"],
                    color=color,
                    alpha=0.15,
                )

            prof = compute_layer_profiles(mrun.records, metric, [status])
            if not prof.empty:
                ax_layer.plot(prof["layer"], prof["mean"], label=label, color=color, linewidth=2.0, marker="o", markersize=3.0)
                ax_layer.fill_between(
                    prof["layer"],
                    np.maximum(0.0, prof["mean"] - prof["sem"]),
                    prof["mean"] + prof["sem"],
                    color=color,
                    alpha=0.15,
                )

        ax_step.set_title(STATUS_LABELS.get(status, status), fontsize=10, fontweight="bold")
        ax_step.set_xlabel("Denoising Step", fontsize=9)
        ax_layer.set_xlabel("Transformer Layer", fontsize=9)
        ax_step.grid(True, linestyle="--", alpha=0.35)
        ax_layer.grid(True, linestyle="--", alpha=0.35)
        if c_idx == 0:
            ax_step.set_ylabel(f"{METRIC_LABELS.get(metric, metric)}\n(Layer-Averaged)", fontsize=9)
            ax_layer.set_ylabel(f"{METRIC_LABELS.get(metric, metric)}\n(Step-Averaged)", fontsize=9)
            ax_step.legend(fontsize=8, frameon=True)

    top_margin = 0.87 if is_synthetic else 0.91
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=top_margin, wspace=0.14, hspace=0.30)
    fig.suptitle(
        f"Cross-Method Comparison: {METRIC_LABELS.get(metric, metric)} (Mean ± SEM)",
        fontsize=12,
        fontweight="bold",
        y=0.945 if is_synthetic else 0.97,
    )
    fig.text(0.5, 0.015, _format_run_citation(method_runs), ha="center", va="bottom", fontsize=8, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def write_deviation_summary_markdown(
    summary_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Write human-readable Markdown summary of KV deviations by method and token status."""
    lines: List[str] = []
    if is_synthetic:
        lines.append(synthetic_markdown_banner())

    lines.append("# KV Cache Deviation Summary (Phase 3)\n\n")
    lines.append(
        "| Method | Run ID | Status | n | K Rel-L2 (mean ± std) | V Rel-L2 (mean ± std) | "
        "K Cos Dist (mean ± std) | V Cos Dist (mean ± std) |\n"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|\n")

    for _, row in summary_df.iterrows():
        def fmt(col: str) -> str:
            m = row.get(f"{col}_mean", np.nan)
            s = row.get(f"{col}_std", np.nan)
            if pd.isna(m):
                return "N/A"
            return f"{m:.4f} ± {s:.4f}"

        lines.append(
            f"| {row['display_method']} | `{row['run_id']}` | {row['token_status']} | "
            f"{int(row['n_problems'])} | {fmt('k_l2_dev')} | {fmt('v_l2_dev')} | "
            f"{fmt('k_cos_dev')} | {fmt('v_cos_dev')} |\n"
        )

    output_path.write_text("".join(lines), encoding="utf-8")
    return output_path


def run_deviation_plots(
    runs_tsv: Path | str,
    raw_dir: Path | str,
    output_dir: Path | str,
    *,
    task: Optional[str] = "3.2",
    dataset: Optional[str] = None,
    run_ids: Optional[Sequence[str]] = None,
    metrics: Sequence[str] = DEVIATION_METRICS,
    statuses: Sequence[str] = PRIMARY_TOKEN_STATUSES,
    exclude_nocache: bool = False,
) -> Dict[str, List[Path]]:
    """Load Phase 3 deviation runs and write all heatmaps, line plots, and summary tables."""
    runs_df = load_runs_tsv(
        runs_tsv,
        status_filter="ok",
        task_filter=None if run_ids else task,
        dataset_filter=dataset,
        run_ids=run_ids,
    )
    if exclude_nocache:
        runs_df = runs_df[~runs_df["method"].str.lower().isin({"no-cache", "no_cache"})].reset_index(drop=True)

    if runs_df.empty:
        raise ValueError(f"No matching status='ok' runs found in {runs_tsv} (task={task}, dataset={dataset}, run_ids={run_ids})")

    raw_base = Path(raw_dir)
    method_runs: List[MethodDeviationRun] = []
    run_dirs: List[Path] = []
    metrics_jsons: List[Dict] = []

    for _, row in runs_df.iterrows():
        run_id = str(row["run_id"])
        rdir = raw_base / run_id
        run_dirs.append(rdir)
        mjson = load_run_metrics(rdir)
        metrics_jsons.append(mjson)
        rec_df = load_deviation_records(rdir)
        n_probs = int(rec_df["problem_id"].nunique()) if not rec_df.empty else int(row["n_problems"])
        method_runs.append(
            MethodDeviationRun(
                method=str(row["method"]),
                run_id=run_id,
                dataset=str(row["dataset"]),
                n_problems=n_probs,
                records=rec_df,
                metrics_json=mjson,
            )
        )

    synthetic = is_synthetic_input(runs_df=runs_df, run_dirs=run_dirs, metrics_list=metrics_jsons)
    out_dir = guard_output_dir(output_dir, is_synthetic=synthetic)

    generated: Dict[str, List[Path]] = {"figures": [], "tables": []}

    for metric in metrics:
        generated["figures"].append(
            plot_method_status_heatmaps(
                method_runs,
                metric=metric,
                statuses=statuses,
                output_path=out_dir / f"heatmap_{metric}_by_method_status.png",
                is_synthetic=synthetic,
            )
        )
        for mrun in method_runs:
            generated["figures"].append(
                plot_per_method_heatmaps(
                    mrun,
                    metric=metric,
                    output_path=out_dir / f"heatmap_{slugify(mrun.method)}_{metric}.png",
                    is_synthetic=synthetic,
                )
            )
        generated["figures"].append(
            plot_step_line_plots(
                method_runs,
                metric=metric,
                statuses=statuses,
                output_path=out_dir / f"deviation_by_step_{metric}.png",
                is_synthetic=synthetic,
            )
        )
        generated["figures"].append(
            plot_layer_line_plots(
                method_runs,
                metric=metric,
                statuses=statuses,
                output_path=out_dir / f"deviation_by_layer_{metric}.png",
                is_synthetic=synthetic,
            )
        )
        generated["figures"].append(
            plot_cross_method_lines(
                method_runs,
                metric=metric,
                statuses=statuses,
                output_path=out_dir / f"deviation_methods_comparison_{metric}.png",
                is_synthetic=synthetic,
            )
        )

    summary_df = summarize_deviations(method_runs, metrics=metrics, statuses=ALL_TOKEN_STATUSES)
    csv_path = out_dir / "deviation_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    generated["tables"].append(csv_path)

    md_path = write_deviation_summary_markdown(
        summary_df,
        out_dir / "deviation_summary.md",
        is_synthetic=synthetic,
    )
    generated["tables"].append(md_path)

    return generated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3 (Task 3.3): Generate Layer x Step heatmaps and token-status line plots."
    )
    parser.add_argument("--runs-tsv", type=Path, default=Path("results/runs.tsv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--task", type=str, default="3.2", help="Task ID in runs.tsv to select (default: 3.2)")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset filter (e.g., gsm8k)")
    parser.add_argument("--run-ids", nargs="+", default=None, help="Explicit run_ids to plot (overrides --task)")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEVIATION_METRICS),
        choices=list(DEVIATION_METRICS) + ["kv_l2_dev", "kv_cos_dev"],
        help="Deviation metrics to plot",
    )
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=list(PRIMARY_TOKEN_STATUSES),
        choices=list(ALL_TOKEN_STATUSES),
        help="Token statuses to plot in main grids and line plots",
    )
    parser.add_argument(
        "--exclude-nocache",
        action="store_true",
        help="Exclude no-cache baseline from plots",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    outputs = run_deviation_plots(
        runs_tsv=args.runs_tsv,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        task=args.task,
        dataset=args.dataset,
        run_ids=args.run_ids,
        metrics=args.metrics,
        statuses=args.statuses,
        exclude_nocache=args.exclude_nocache,
    )
    print(f"Generated {len(outputs['figures'])} figures and {len(outputs['tables'])} tables in {args.output_dir}")


if __name__ == "__main__":
    main()
