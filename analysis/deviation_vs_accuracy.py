#!/usr/bin/env python3
"""
Phase 4 (Task 4.1): Per-method mean KV deviation vs accuracy drop from no-cache.

Reads accuracy metrics from `results/runs.tsv` (e.g., Phase 2 matched comparison,
task 2.2) and deviation records from `results/raw/<run_id>/deviation_records.jsonl`
(Phase 3, task 3.2), then produces:
  1. Scatter plot (`deviation_vs_accuracy_drop.png`): K/V L2 & cosine deviation
     vs accuracy drop (percentage points) from no-cache.
  2. Status-stratified scatter plot (`deviation_vs_accuracy_by_status.png`):
     prompt / decoded / masked deviation vs accuracy drop.
  3. Small comparison tables (`deviation_vs_accuracy_table.md` and `.csv`) citing
     every accuracy and deviation `run_id`.

Example usage (real runs):
    .venv/bin/python analysis/deviation_vs_accuracy.py \
        --runs-tsv results/runs.tsv \
        --raw-dir results/raw \
        --output-dir figures \
        --accuracy-task 2.2 \
        --deviation-task 3.2
"""

from __future__ import annotations

import argparse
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
    DEVIATION_METRICS,
    METRIC_LABELS,
    PRIMARY_TOKEN_STATUSES,
    STATUS_LABELS,
    add_synthetic_watermark,
    display_method_name,
    guard_output_dir,
    is_synthetic_input,
    load_deviation_records,
    load_run_metrics,
    load_runs_tsv,
    method_color,
    synthetic_markdown_banner,
)


def _canonical_method(method: str) -> str:
    return method.strip().lower().replace("_", "-")


def _summarize_run_deviation(
    records_df: pd.DataFrame,
    status: str,
) -> Dict[str, float]:
    """Compute per-problem mean & SEM across problems for a given token status."""
    sub = records_df[records_df["token_status"] == status]
    if sub.empty:
        return {}
    cols = ["k_l2_dev", "v_l2_dev", "kv_l2_dev", "k_cos_dev", "v_cos_dev", "kv_cos_dev"]
    per_prob = sub.groupby("problem_id", as_index=False)[cols].mean()
    n = int(per_prob["problem_id"].nunique())
    out: Dict[str, float] = {"n_problems_dev": float(n)}
    for col in cols:
        vals = per_prob[col].dropna()
        mean_v = float(vals.mean()) if len(vals) > 0 else np.nan
        std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        sem_v = std_v / np.sqrt(max(len(vals), 1))
        out[f"{col}_mean"] = mean_v
        out[f"{col}_sem"] = sem_v
    return out


def _safe_correlation(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute (Pearson r, Spearman rho) safely; returns (nan, nan) if degenerate."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    if len(xv) < 3 or np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return float("nan"), float("nan")
    r = float(stats.pearsonr(xv, yv).statistic)
    rho = float(stats.spearmanr(xv, yv).statistic)
    return r, rho


def build_method_summary_table(
    acc_runs_df: pd.DataFrame,
    dev_runs_df: pd.DataFrame,
    raw_dir: Path,
    *,
    baseline_method: str = "no-cache",
    primary_status: str = "all",
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Path], List[Dict]]:
    """
    Join accuracy runs with deviation runs by canonical method name and compute
    accuracy drop relative to the no-cache baseline.

    Returns:
      - method_df: one row per method with accuracy, accuracy_drop_pp, and primary-status deviation
      - status_df: one row per (method, token_status) for status-stratified scatter plots
      - inspected_run_dirs, loaded_metrics_jsons (for synthetic detection)
    """
    if acc_runs_df.empty:
        raise ValueError("No accuracy runs available to build deviation vs accuracy summary.")

    # Keep latest ok row per canonical method
    acc_latest = (
        acc_runs_df.assign(_canon=acc_runs_df["method"].map(_canonical_method))
        .drop_duplicates(subset=["_canon"], keep="last")
        .reset_index(drop=True)
    )
    dev_latest = (
        dev_runs_df.assign(_canon=dev_runs_df["method"].map(_canonical_method))
        .drop_duplicates(subset=["_canon"], keep="last")
        .reset_index(drop=True)
        if not dev_runs_df.empty
        else pd.DataFrame(columns=list(acc_runs_df.columns) + ["_canon"])
    )

    baseline_canon = _canonical_method(baseline_method)
    base_rows = acc_latest[acc_latest["_canon"] == baseline_canon]
    if base_rows.empty:
        raise ValueError(
            f"Baseline method '{baseline_method}' not found in accuracy runs "
            f"(available methods: {acc_latest['method'].tolist()})."
        )
    baseline_acc = float(base_rows.iloc[0]["accuracy"])
    if pd.isna(baseline_acc):
        raise ValueError(f"Baseline run '{base_rows.iloc[0]['run_id']}' has NaN accuracy.")

    dev_by_canon = {row["_canon"]: row for _, row in dev_latest.iterrows()}

    method_rows: List[Dict] = []
    status_rows: List[Dict] = []
    inspected_dirs: List[Path] = []
    metrics_jsons: List[Dict] = []

    for _, acc_row in acc_latest.iterrows():
        canon = acc_row["_canon"]
        method = str(acc_row["method"])
        acc_run_id = str(acc_row["run_id"])
        acc_val = float(acc_row["accuracy"])
        acc_drop = baseline_acc - acc_val  # positive = accuracy drop relative to no-cache

        acc_dir = raw_dir / acc_run_id
        if acc_dir.exists():
            inspected_dirs.append(acc_dir)
            metrics_jsons.append(load_run_metrics(acc_dir))

        dev_row = dev_by_canon.get(canon)
        if dev_row is not None:
            dev_run_id = str(dev_row["run_id"])
            dev_dir = raw_dir / dev_run_id
            inspected_dirs.append(dev_dir)
            metrics_jsons.append(load_run_metrics(dev_dir))
            records_df = load_deviation_records(dev_dir)
            primary_stats = _summarize_run_deviation(records_df, primary_status)
            if not primary_stats and primary_status != "all":
                primary_stats = _summarize_run_deviation(records_df, "all")
            n_dev = int(primary_stats.get("n_problems_dev", dev_row["n_problems"]))

            for st in PRIMARY_TOKEN_STATUSES:
                st_stats = _summarize_run_deviation(records_df, st)
                if st_stats:
                    status_rows.append({
                        "method": method,
                        "display_method": display_method_name(method),
                        "accuracy_run_id": acc_run_id,
                        "deviation_run_id": dev_run_id,
                        "token_status": st,
                        "accuracy": acc_val,
                        "accuracy_drop_pp": acc_drop,
                        **st_stats,
                    })
        elif canon == baseline_canon:
            # No-cache baseline has exact 0.0 deviation by construction (verified by referee test).
            dev_run_id = "exact-zero (no-cache)"
            n_dev = 0
            primary_stats = {
                f"{col}_{stat}": 0.0
                for col in ("k_l2_dev", "v_l2_dev", "kv_l2_dev", "k_cos_dev", "v_cos_dev", "kv_cos_dev")
                for stat in ("mean", "sem")
            }
            for st in PRIMARY_TOKEN_STATUSES:
                status_rows.append({
                    "method": method,
                    "display_method": display_method_name(method),
                    "accuracy_run_id": acc_run_id,
                    "deviation_run_id": dev_run_id,
                    "token_status": st,
                    "accuracy": acc_val,
                    "accuracy_drop_pp": 0.0,
                    "n_problems_dev": 0.0,
                    **primary_stats,
                })
        else:
            # Skip methods that lack deviation runs so we never fabricate numbers (Rule 3)
            continue

        method_rows.append({
            "method": method,
            "display_method": display_method_name(method),
            "dataset": str(acc_row["dataset"]),
            "accuracy_run_id": acc_run_id,
            "deviation_run_id": dev_run_id,
            "n_problems_acc": int(acc_row["n_problems"]) if not pd.isna(acc_row["n_problems"]) else 0,
            "n_problems_dev": n_dev,
            "accuracy": acc_val,
            "accuracy_drop_pp": acc_drop,
            "tokens_per_s": float(acc_row["tokens_per_s"]) if not pd.isna(acc_row["tokens_per_s"]) else np.nan,
            "k_l2_dev_mean": primary_stats.get("k_l2_dev_mean", np.nan),
            "k_l2_dev_sem": primary_stats.get("k_l2_dev_sem", 0.0),
            "v_l2_dev_mean": primary_stats.get("v_l2_dev_mean", np.nan),
            "v_l2_dev_sem": primary_stats.get("v_l2_dev_sem", 0.0),
            "kv_l2_dev_mean": primary_stats.get("kv_l2_dev_mean", np.nan),
            "kv_l2_dev_sem": primary_stats.get("kv_l2_dev_sem", 0.0),
            "k_cos_dev_mean": primary_stats.get("k_cos_dev_mean", np.nan),
            "k_cos_dev_sem": primary_stats.get("k_cos_dev_sem", 0.0),
            "v_cos_dev_mean": primary_stats.get("v_cos_dev_mean", np.nan),
            "v_cos_dev_sem": primary_stats.get("v_cos_dev_sem", 0.0),
            "kv_cos_dev_mean": primary_stats.get("kv_cos_dev_mean", np.nan),
            "kv_cos_dev_sem": primary_stats.get("kv_cos_dev_sem", 0.0),
        })

    if not method_rows:
        raise ValueError("No methods matched between accuracy runs and deviation runs.")

    method_df = pd.DataFrame(method_rows).sort_values("kv_l2_dev_mean").reset_index(drop=True)
    status_df = pd.DataFrame(status_rows)
    return method_df, status_df, inspected_dirs, metrics_jsons


def plot_deviation_vs_accuracy_scatter(
    method_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """2x2 scatter plot of K/V relative L2 and cosine distance vs accuracy drop (pp)."""
    metrics_2x2 = [
        ("k_l2_dev", "Key Relative L2 Deviation"),
        ("v_l2_dev", "Value Relative L2 Deviation"),
        ("k_cos_dev", "Key Cosine Distance (1 - cos)"),
        ("v_cos_dev", "Value Cosine Distance (1 - cos)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), sharey=True)
    axes_flat = axes.ravel()

    n_methods = len(method_df)
    for ax, (metric, xlabel) in zip(axes_flat, metrics_2x2):
        x = method_df[f"{metric}_mean"].to_numpy(dtype=float)
        xerr = method_df[f"{metric}_sem"].to_numpy(dtype=float)
        y = method_df["accuracy_drop_pp"].to_numpy(dtype=float)

        ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.0, zorder=1)

        for idx, row in method_df.iterrows():
            c = method_color(str(row["method"]), idx)
            ax.errorbar(
                row[f"{metric}_mean"],
                row["accuracy_drop_pp"],
                xerr=row[f"{metric}_sem"],
                fmt="o",
                color=c,
                markersize=8,
                capsize=3,
                linewidth=1.5,
                zorder=3,
            )
            ax.annotate(
                str(row["display_method"]),
                (row[f"{metric}_mean"], row["accuracy_drop_pp"]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8.5,
                color=c,
                fontweight="bold",
            )

        r, rho = _safe_correlation(x, y)
        if np.isfinite(r):
            note = f"Pearson r={r:.2f}, Spearman ρ={rho:.2f} (n={n_methods}"
            note += "; descriptive)" if n_methods < 6 else ")"
            ax.text(
                0.03,
                0.95,
                note,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.88},
            )

        ax.set_xlabel(f"Mean {xlabel} (± SEM)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.margins(x=0.18, y=0.20)

    axes[0, 0].set_ylabel("Accuracy Drop vs No-Cache (pp)", fontsize=9.5)
    axes[1, 0].set_ylabel("Accuracy Drop vs No-Cache (pp)", fontsize=9.5)

    top_margin = 0.88 if is_synthetic else 0.92
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11, top=top_margin, wspace=0.16, hspace=0.28)
    fig.suptitle(
        "Mean KV Cache Deviation vs Accuracy Drop from No-Cache Baseline",
        fontsize=12,
        fontweight="bold",
        y=0.95 if is_synthetic else 0.97,
    )

    citations = [
        f"{r['display_method']} (acc={r['accuracy_run_id']}, dev={r['deviation_run_id']})"
        for _, r in method_df.iterrows()
    ]
    fig.text(0.5, 0.015, "Runs — " + " | ".join(citations), ha="center", va="bottom", fontsize=7.5, color="#444444")
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_deviation_vs_accuracy_by_status(
    status_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """2x3 scatter grid: Mean K/V L2 & Cosine Distance vs Accuracy Drop by token status."""
    statuses = [s for s in PRIMARY_TOKEN_STATUSES if s in set(status_df["token_status"].unique())]
    if not statuses:
        raise ValueError("No token statuses available for status-stratified scatter plot.")

    metrics_rows = [
        ("kv_l2_dev", METRIC_LABELS["kv_l2_dev"]),
        ("kv_cos_dev", METRIC_LABELS["kv_cos_dev"]),
    ]

    fig, axes = plt.subplots(len(metrics_rows), len(statuses), figsize=(4.2 * len(statuses), 6.8), squeeze=False, sharey="row")

    for r_idx, (metric, mlabel) in enumerate(metrics_rows):
        for c_idx, st in enumerate(statuses):
            ax = axes[r_idx, c_idx]
            sub = status_df[status_df["token_status"] == st].reset_index(drop=True)
            ax.axhline(0.0, color="#888888", linestyle="--", linewidth=1.0, zorder=1)

            for m_idx, row in sub.iterrows():
                c = method_color(str(row["method"]), m_idx)
                ax.errorbar(
                    row[f"{metric}_mean"],
                    row["accuracy_drop_pp"],
                    xerr=row[f"{metric}_sem"],
                    fmt="o",
                    color=c,
                    markersize=7.5,
                    capsize=3,
                    zorder=3,
                )
                ax.annotate(
                    str(row["display_method"]),
                    (row[f"{metric}_mean"], row["accuracy_drop_pp"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                    color=c,
                    fontweight="bold",
                )

            if r_idx == 0:
                ax.set_title(STATUS_LABELS.get(st, st), fontsize=10.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel("Accuracy Drop vs No-Cache (pp)", fontsize=9)
            ax.set_xlabel(mlabel, fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.margins(x=0.20, y=0.22)

    top_margin = 0.87 if is_synthetic else 0.91
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.10, top=top_margin, wspace=0.16, hspace=0.32)
    fig.suptitle(
        "Token-Status KV Deviation vs Accuracy Drop from No-Cache",
        fontsize=12,
        fontweight="bold",
        y=0.945 if is_synthetic else 0.97,
    )
    if is_synthetic:
        add_synthetic_watermark(fig)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def write_method_table_markdown(
    method_df: pd.DataFrame,
    output_path: Path,
    *,
    is_synthetic: bool = False,
) -> Path:
    """Write Task 4.1 summary Markdown table citing every accuracy and deviation run_id."""
    lines: List[str] = []
    if is_synthetic:
        lines.append(synthetic_markdown_banner())

    lines.append("# Mean KV Deviation vs Accuracy Drop by Method (Phase 4.1)\n\n")
    lines.append(
        "| Method | Acc Run ID | Dev Run ID | n (acc / dev) | Accuracy (%) | "
        "Acc Drop vs No-Cache (pp) | Mean K Rel-L2 | Mean V Rel-L2 | "
        "Mean K Cos Dist | Mean V Cos Dist |\n"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n")

    for _, r in method_df.iterrows():
        lines.append(
            f"| {r['display_method']} | `{r['accuracy_run_id']}` | `{r['deviation_run_id']}` | "
            f"{int(r['n_problems_acc'])} / {int(r['n_problems_dev'])} | "
            f"{r['accuracy']:.2f} | {r['accuracy_drop_pp']:+.2f} | "
            f"{r['k_l2_dev_mean']:.4f} | {r['v_l2_dev_mean']:.4f} | "
            f"{r['k_cos_dev_mean']:.4f} | {r['v_cos_dev_mean']:.4f} |\n"
        )

    n_methods = len(method_df)
    r_l2, rho_l2 = _safe_correlation(
        method_df["kv_l2_dev_mean"].to_numpy(dtype=float),
        method_df["accuracy_drop_pp"].to_numpy(dtype=float),
    )
    r_cos, rho_cos = _safe_correlation(
        method_df["kv_cos_dev_mean"].to_numpy(dtype=float),
        method_df["accuracy_drop_pp"].to_numpy(dtype=float),
    )
    lines.append("\n")
    lines.append(
        f"_Notes:_ Positive accuracy drop indicates lower accuracy than the no-cache baseline. "
        f"Across n={n_methods} methods, descriptive correlation with accuracy drop is "
        f"r={r_l2:.3f} (ρ={rho_l2:.3f}) for mean K/V relative L2 and "
        f"r={r_cos:.3f} (ρ={rho_cos:.3f}) for mean K/V cosine distance"
    )
    if n_methods < 6:
        lines.append(" (small number of methods; descriptive only, do not overclaim significance)")
    lines.append(".\n")

    output_path.write_text("".join(lines), encoding="utf-8")
    return output_path


def run_deviation_vs_accuracy(
    runs_tsv: Path | str,
    raw_dir: Path | str,
    output_dir: Path | str,
    *,
    accuracy_task: Optional[str] = "2.2",
    deviation_task: Optional[str] = "3.2",
    dataset: Optional[str] = None,
    baseline_method: str = "no-cache",
    primary_status: str = "all",
    accuracy_run_ids: Optional[Sequence[str]] = None,
    deviation_run_ids: Optional[Sequence[str]] = None,
) -> Dict[str, List[Path]]:
    """Run Task 4.1 analysis and write scatter plots and tables."""
    acc_runs_df = load_runs_tsv(
        runs_tsv,
        status_filter="ok",
        task_filter=None if accuracy_run_ids else accuracy_task,
        dataset_filter=dataset,
        run_ids=accuracy_run_ids,
    )
    dev_runs_df = load_runs_tsv(
        runs_tsv,
        status_filter="ok",
        task_filter=None if deviation_run_ids else deviation_task,
        dataset_filter=dataset,
        run_ids=deviation_run_ids,
    )

    raw_base = Path(raw_dir)
    method_df, status_df, inspected_dirs, metrics_jsons = build_method_summary_table(
        acc_runs_df,
        dev_runs_df,
        raw_base,
        baseline_method=baseline_method,
        primary_status=primary_status,
    )

    synthetic = is_synthetic_input(
        runs_df=pd.concat([acc_runs_df, dev_runs_df], ignore_index=True),
        run_dirs=inspected_dirs,
        metrics_list=metrics_jsons,
    )
    out_dir = guard_output_dir(output_dir, is_synthetic=synthetic)

    generated: Dict[str, List[Path]] = {"figures": [], "tables": []}

    generated["figures"].append(
        plot_deviation_vs_accuracy_scatter(
            method_df,
            out_dir / "deviation_vs_accuracy_drop.png",
            is_synthetic=synthetic,
        )
    )
    if not status_df.empty:
        generated["figures"].append(
            plot_deviation_vs_accuracy_by_status(
                status_df,
                out_dir / "deviation_vs_accuracy_by_status.png",
                is_synthetic=synthetic,
            )
        )

    csv_path = out_dir / "deviation_vs_accuracy_table.csv"
    method_df.to_csv(csv_path, index=False)
    generated["tables"].append(csv_path)

    md_path = write_method_table_markdown(
        method_df,
        out_dir / "deviation_vs_accuracy_table.md",
        is_synthetic=synthetic,
    )
    generated["tables"].append(md_path)

    return generated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4.1: Plot and tabulate mean KV deviation vs accuracy drop from no-cache."
    )
    parser.add_argument("--runs-tsv", type=Path, default=Path("results/runs.tsv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--accuracy-task", type=str, default="2.2", help="Task ID in runs.tsv for accuracy (default: 2.2)")
    parser.add_argument("--deviation-task", type=str, default="3.2", help="Task ID in runs.tsv for deviation (default: 3.2)")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset filter (e.g., gsm8k)")
    parser.add_argument("--baseline-method", type=str, default="no-cache", help="Baseline method name (default: no-cache)")
    parser.add_argument("--token-status", type=str, default="all", help="Primary token status for main scatter plot (default: all)")
    parser.add_argument("--accuracy-run-ids", nargs="+", default=None, help="Explicit accuracy run_ids")
    parser.add_argument("--deviation-run-ids", nargs="+", default=None, help="Explicit deviation run_ids")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    outputs = run_deviation_vs_accuracy(
        runs_tsv=args.runs_tsv,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        accuracy_task=args.accuracy_task,
        deviation_task=args.deviation_task,
        dataset=args.dataset,
        baseline_method=args.baseline_method,
        primary_status=args.token_status,
        accuracy_run_ids=args.accuracy_run_ids,
        deviation_run_ids=args.deviation_run_ids,
    )
    print(f"Generated {len(outputs['figures'])} figures and {len(outputs['tables'])} tables in {args.output_dir}")


if __name__ == "__main__":
    main()
