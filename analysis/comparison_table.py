"""
Task 2.3: Build the matched comparison table (``figures/comparison_table.md``)
from ``results/runs.tsv`` with a ``published`` column citing the paper and table
for every method.

Also generates a CSV companion (``figures/comparison_table.csv``) and a
Phase 2 accuracy-vs-throughput Pareto figure (``figures/phase2_tradeoff.png``).

Usage::

    python analysis/comparison_table.py \\
        --runs-tsv results/runs.tsv \\
        --out-md figures/comparison_table.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.io_utils import (
    METHOD_COLORS,
    METHOD_DISPLAY_NAMES,
    load_runs_tsv,
)

METHOD_ORDER = ("no-cache", "dkv-cache", "fast-dllm-prefix", "fast-dllm-dual")
METHOD_MARKERS = {
    "no-cache": "s",
    "dkv-cache": "^",
    "fast-dllm-prefix": "o",
    "fast-dllm-dual": "D",
}

# Canonical published references matching configs/phase1_*.yaml
PUBLISHED_REFERENCES: Dict[str, Dict[str, str]] = {
    "no-cache": {
        "accuracy": "77.5%",
        "citation": "Nie et al. (2025), Table 4 (4-shot)",
        "paper": "Nie et al. (2025), LLaDA (arXiv:2502.09992)",
        "table": "Table 4 (LLaDA-8B-Instruct, 4-shot, gen_len=256)",
    },
    "dkv-cache": {
        "accuracy": "78.85%",
        "citation": "Ma et al. (2025), Table 1 (0-shot, Decode)",
        "paper": "Ma et al. (2025), dKV-Cache (arXiv:2505.15781)",
        "table": "Table 1 (LLaDA-8B-Instruct, dKV-Cache-Decode, 0-shot, L=8)",
    },
    "fast-dllm-prefix": {
        "accuracy": "79.5%",
        "citation": "Wu et al. (2025), Table 1 (5-shot, PrefixCache)",
        "paper": "Wu et al. (2025), Fast-dLLM (arXiv:2505.22618)",
        "table": "Table 1 (LLaDA-8B-Instruct, PrefixCache, 5-shot, gen_len=256)",
    },
    "fast-dllm-dual": {
        "accuracy": "76.9%",
        "citation": "Wu et al. (2025), Table 5 (8-shot, DualCache+Parallel)",
        "paper": "Wu et al. (2025), Fast-dLLM (arXiv:2505.22618)",
        "table": "Table 5 (LLaDA-8B-Instruct, DualCache + Parallel threshold=0.9, 8-shot)",
    },
}

PHASE1_TASKS = ("1.1", "1.2", "1.3", "1.4")


def _select_latest_per_method(
    runs_df: pd.DataFrame,
    tasks: tuple[str, ...],
    min_problems: int = 200,
) -> Dict[str, pd.Series]:
    """Return the latest ``status=ok`` row per method matching ``tasks`` and ``n_problems``."""
    sub = runs_df[
        (runs_df["status"].astype(str) == "ok")
        & (runs_df["task"].astype(str).isin(tasks))
        & (pd.to_numeric(runs_df["n_problems"], errors="coerce") >= min_problems)
    ]
    out: Dict[str, pd.Series] = {}
    for _, row in sub.iterrows():
        out[str(row["method"])] = row
    return out


def _load_metrics_json(results_raw_dir: Path, run_id: str) -> Dict:
    path = results_raw_dir / run_id / "metrics.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison_dataframe(
    runs_df: pd.DataFrame,
    results_raw_dir: Path = REPO_ROOT / "results" / "raw",
    phase2_task: str = "2.2",
    min_problems: int = 200,
) -> pd.DataFrame:
    """Construct the tidy Phase 2 + Phase 1 + Published comparison DataFrame."""
    p2 = _select_latest_per_method(runs_df, tasks=(phase2_task,), min_problems=min_problems)
    p1 = _select_latest_per_method(runs_df, tasks=PHASE1_TASKS, min_problems=min_problems)

    if not p2:
        raise ValueError(
            f"No completed task={phase2_task} runs with n_problems>={min_problems} found."
        )

    base_row = p2.get("no-cache")
    base_acc = float(base_row["accuracy"]) if base_row is not None else float("nan")
    base_lat = float(base_row["latency_s"]) if base_row is not None else float("nan")

    rows: List[Dict] = []
    for method in METHOD_ORDER:
        if method not in p2:
            continue
        r2 = p2[method]
        r1 = p1.get(method)
        m2 = _load_metrics_json(results_raw_dir, str(r2["run_id"]))
        m1 = _load_metrics_json(results_raw_dir, str(r1["run_id"])) if r1 is not None else {}

        acc = float(r2["accuracy"])
        lat = float(r2["latency_s"])
        tps = float(r2["tokens_per_s"])
        mem = float(r2["peak_mem_gb"])
        delta_acc = acc - base_acc if np.isfinite(base_acc) else float("nan")
        speedup = base_lat / lat if (np.isfinite(base_lat) and lat > 0) else float("nan")

        pub = PUBLISHED_REFERENCES.get(method, {"accuracy": "—", "citation": "—"})
        published_str = f"{pub['accuracy']} ({pub['citation']})"

        rows.append(
            {
                "method": method,
                "method_label": METHOD_DISPLAY_NAMES.get(method, method),
                "run_id": str(r2["run_id"]),
                "n_problems": int(r2["n_problems"]),
                "accuracy": acc,
                "correct": m2.get("correct"),
                "delta_acc_pp": delta_acc,
                "tokens_per_s": tps,
                "latency_s": lat,
                "speedup": speedup,
                "peak_mem_gb": mem,
                "avg_nfe": m2.get("avg_nfe", float(r2["steps"])),
                "avg_prompt_len": m2.get("avg_prompt_len"),
                "published": published_str,
                "phase1_run_id": str(r1["run_id"]) if r1 is not None else "—",
                "phase1_accuracy": float(r1["accuracy"]) if r1 is not None else float("nan"),
                "phase1_tokens_per_s": float(r1["tokens_per_s"]) if r1 is not None else float("nan"),
                "phase1_avg_nfe": m1.get("avg_nfe"),
                "phase1_avg_prompt_len": m1.get("avg_prompt_len"),
                "phase1_prompt_style": m1.get("prompt_style", "—"),
                "phase1_threshold": m1.get("threshold"),
                "commit": str(r2["commit"]),
            }
        )

    return pd.DataFrame(rows)


def render_comparison_markdown(
    df: pd.DataFrame,
    shared_config_path: Optional[Path] = REPO_ROOT / "configs" / "shared.yaml",
) -> str:
    """Format the comparison DataFrame into a Markdown report table."""
    shared_summary = (
        "4-shot OpenCompass prompt (`llada_4shot_opencompass`), `gen_len=256`, "
        "`steps=256`, `block_length=32`, parallel/threshold decoding OFF, "
        "`remasking=low_confidence`, `temperature=0.0`, `cache_reloading_step=8` (dKV-Cache), "
        "2 warm-up problems excluded from timing and peak VRAM."
    )
    if shared_config_path is not None and shared_config_path.exists():
        with open(shared_config_path, "r", encoding="utf-8") as f:
            scfg = yaml.safe_load(f) or {}
        shared_summary = (
            f"status=`{scfg.get('status', 'LOCKED')}`, dataset=`{scfg.get('dataset', 'gsm8k')}` "
            f"(`n={scfg.get('n_problems', 200)}` comparison set, `seed={scfg.get('seed', 0)}`), "
            f"prompt=`{scfg.get('prompt_style', 'llada_4shot_opencompass')}`, "
            f"`gen_length={scfg.get('gen_length', 256)}`, `steps={scfg.get('steps', 256)}`, "
            f"`block_length={scfg.get('block_length', 32)}`, "
            f"parallel decoding OFF (`threshold={scfg.get('threshold')}`, `factor={scfg.get('factor')}`), "
            f"`remasking={scfg.get('remasking', 'low_confidence')}`, `temperature={scfg.get('temperature', 0.0)}`, "
            f"`cache_reloading_step={scfg.get('cache_reloading_step', 8)}` (dKV-Cache), "
            f"`warmup_problems={scfg.get('warmup_problems', 2)}` excluded from timing/VRAM."
        )

    lines: List[str] = [
        "# Phase 2 Matched Comparison Table — LLaDA-8B-Instruct on GSM8K",
        "",
        "Generated from `results/runs.tsv` by `analysis/comparison_table.py`.",
        "",
        f"**Locked shared settings (`configs/shared.yaml`):** {shared_summary}",
        "",
        "## Table 1: Matched Comparison (Phase 2, `n = 200` GSM8K problems, NVIDIA RTX 5000 Ada)",
        "",
        "| Method | Accuracy (%) | Δ Acc (pp) | Throughput (tok/s) | Latency (s/prob) | Speedup | Peak Mem (GB) | Published | Run ID |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    for _, r in df.iterrows():
        delta_str = f"{r['delta_acc_pp']:+.2f}" if np.isfinite(r["delta_acc_pp"]) else "—"
        spd_str = f"{r['speedup']:.2f}×" if np.isfinite(r["speedup"]) else "—"
        correct_str = f" ({int(r['correct'])}/{int(r['n_problems'])})" if pd.notna(r["correct"]) else ""
        lines.append(
            f"| {r['method_label']} | {r['accuracy']:.2f}%{correct_str} | {delta_str} | "
            f"{r['tokens_per_s']:.2f} | {r['latency_s']:.3f} | {spd_str} | "
            f"{r['peak_mem_gb']:.3f} | {r['published']} | `{r['run_id']}` |"
        )

    lines.extend(
        [
            "",
            "> **Note on the `Published` column:** Each published figure was evaluated on the full "
            "1,319-problem GSM8K test set under that paper's own prompt and decoding configuration "
            "(varying shot count, prompt length, and parallel decoding). Our Phase 1 runs reproduce "
            "those paper-specific settings on the 200-problem comparison set (Table 2); our Phase 2 "
            "runs (Table 1) hold every shared setting fixed so that throughput, latency, peak VRAM, "
            "and accuracy isolate KV caching alone.",
            "",
            "## Table 2: Phase 1 (Paper Settings) vs Phase 2 (Matched Settings)",
            "",
            "| Method | Phase 1 Prompt | Phase 1 Avg Prompt Len | Phase 1 Avg NFE | Phase 1 Threshold | Phase 1 Acc (%) | Phase 1 Tok/s | Phase 2 Acc (%) | Phase 2 Tok/s | Phase 1 Run ID |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for _, r in df.iterrows():
        p1_acc = f"{r['phase1_accuracy']:.2f}%" if pd.notna(r["phase1_accuracy"]) else "—"
        p1_tps = f"{r['phase1_tokens_per_s']:.2f}" if pd.notna(r["phase1_tokens_per_s"]) else "—"
        p1_plen = f"{float(r['phase1_avg_prompt_len']):.1f}" if pd.notna(r["phase1_avg_prompt_len"]) else "—"
        p1_nfe = f"{float(r['phase1_avg_nfe']):.1f}" if pd.notna(r["phase1_avg_nfe"]) else "—"
        p1_thr = f"{r['phase1_threshold']}" if pd.notna(r["phase1_threshold"]) and r["phase1_threshold"] is not None else "OFF"
        p1_rid = f"`{r['phase1_run_id']}`" if r["phase1_run_id"] != "—" else "—"
        lines.append(
            f"| {r['method_label']} | `{r['phase1_prompt_style']}` | {p1_plen} | {p1_nfe} | "
            f"{p1_thr} | {p1_acc} | {p1_tps} | {r['accuracy']:.2f}% | {r['tokens_per_s']:.2f} | {p1_rid} |"
        )

    lines.append("")
    return "\n".join(lines)


def plot_phase2_tradeoff(df: pd.DataFrame, out_path: Path) -> Path:
    """Create a 2-panel Phase 2 matched accuracy-vs-throughput & speedup/VRAM figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Accuracy vs Throughput
    for _, r in df.iterrows():
        m = str(r["method"])
        ax1.scatter(
            r["tokens_per_s"],
            r["accuracy"],
            color=METHOD_COLORS.get(m, "#333333"),
            marker=METHOD_MARKERS.get(m, "o"),
            s=130,
            edgecolor="black",
            linewidth=0.9,
            zorder=4,
            label=r["method_label"],
        )
        offset_y = 0.25 if m != "fast-dllm-dual" else -0.45
        offset_x = -0.3 if m == "fast-dllm-dual" else 0.15
        ax1.annotate(
            f"{r['method_label']}\n({r['accuracy']:.1f}%, {r['speedup']:.2f}×)",
            xy=(r["tokens_per_s"], r["accuracy"]),
            xytext=(r["tokens_per_s"] + offset_x, r["accuracy"] + offset_y),
            fontsize=8.5,
            fontweight="bold",
            color=METHOD_COLORS.get(m, "#333333"),
        )

    ax1.set_title("A. Accuracy vs. Throughput (Matched 4-Shot, Parallel OFF)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Throughput (tokens / s)")
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_xlim(2.0, max(df["tokens_per_s"]) + 2.8)
    ax1.set_ylim(min(df["accuracy"]) - 1.5, max(df["accuracy"]) + 1.5)
    ax1.grid(True, alpha=0.3)

    # Panel B: Speedup and Peak VRAM
    x = np.arange(len(df))
    colors = [METHOD_COLORS.get(str(m), "#333333") for m in df["method"]]
    bars = ax2.bar(x, df["speedup"], width=0.55, color=colors, edgecolor="black", linewidth=0.8)
    for bar, spd, mem in zip(bars, df["speedup"], df["peak_mem_gb"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.08,
            f"{spd:.2f}×\n({mem:.1f} GB)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["method_label"], rotation=12, ha="right", fontsize=9)
    ax2.set_ylabel("Speedup vs. No-Cache (×)")
    ax2.set_ylim(0, max(df["speedup"]) + 0.9)
    ax2.set_title("B. Pure KV-Caching Speedup & Peak VRAM", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Phase 2 Matched Comparison — LLaDA-8B-Instruct on GSM8K (n = 200, gen_len = 256, steps = 256)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_comparison_table(
    runs_tsv: Path = REPO_ROOT / "results" / "runs.tsv",
    results_raw_dir: Path = REPO_ROOT / "results" / "raw",
    shared_config_path: Path = REPO_ROOT / "configs" / "shared.yaml",
    out_md: Path = REPO_ROOT / "figures" / "comparison_table.md",
    out_csv: Optional[Path] = REPO_ROOT / "figures" / "comparison_table.csv",
    out_png: Optional[Path] = REPO_ROOT / "figures" / "phase2_tradeoff.png",
    phase2_task: str = "2.2",
    min_problems: int = 200,
) -> pd.DataFrame:
    """Build comparison DataFrame and write Markdown, CSV, and optional plot."""
    runs_df = load_runs_tsv(runs_tsv)
    df = build_comparison_dataframe(
        runs_df=runs_df,
        results_raw_dir=results_raw_dir,
        phase2_task=phase2_task,
        min_problems=min_problems,
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_comparison_markdown(df, shared_config_path=shared_config_path)
    out_md.write_text(md_text, encoding="utf-8")

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

    if out_png is not None:
        plot_phase2_tradeoff(df, out_png)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2.3: Generate figures/comparison_table.md from results/runs.tsv")
    parser.add_argument("--runs-tsv", type=Path, default=REPO_ROOT / "results" / "runs.tsv")
    parser.add_argument("--results-raw-dir", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--shared-config", type=Path, default=REPO_ROOT / "configs" / "shared.yaml")
    parser.add_argument("--out-md", type=Path, default=REPO_ROOT / "figures" / "comparison_table.md")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "figures" / "comparison_table.csv")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "figures" / "phase2_tradeoff.png")
    parser.add_argument("--phase2-task", type=str, default="2.2")
    parser.add_argument("--min-problems", type=int, default=200)
    args = parser.parse_args()

    df = run_comparison_table(
        runs_tsv=args.runs_tsv,
        results_raw_dir=args.results_raw_dir,
        shared_config_path=args.shared_config,
        out_md=args.out_md,
        out_csv=args.out_csv,
        out_png=args.out_png,
        phase2_task=args.phase2_task,
        min_problems=args.min_problems,
    )
    print(f"Wrote {args.out_md} ({len(df)} methods)")
    if args.out_csv:
        print(f"Wrote {args.out_csv}")
    if args.out_png:
        print(f"Wrote {args.out_png}")


if __name__ == "__main__":
    main()
