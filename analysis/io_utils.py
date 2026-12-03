"""
Shared I/O, validation, and synthetic-data safety helpers for analysis scripts.

Enforces program.md Hard Rules:
- Rule 3: Every reported number traces back to a recorded run_id in runs.tsv.
- Rule 10: Synthetic test data must be clearly labeled and must NEVER be written
  into the repository's `figures/` or `results/` directories.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent

RUNS_TSV_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "date",
    "task",
    "method",
    "dataset",
    "gen_len",
    "steps",
    "block",
    "n_problems",
    "accuracy",
    "tokens_per_s",
    "latency_s",
    "peak_mem_gb",
    "commit",
    "status",
    "note",
)

PRIMARY_TOKEN_STATUSES: Tuple[str, ...] = ("prompt", "decoded", "masked")

ALL_TOKEN_STATUSES: Tuple[str, ...] = (
    "all",
    "prompt",
    "decoded",
    "masked",
    "masked_in_block",
    "masked_future",
)

DEVIATION_METRICS: Tuple[str, ...] = (
    "k_l2_dev",
    "v_l2_dev",
    "k_cos_dev",
    "v_cos_dev",
)

METRIC_LABELS: Dict[str, str] = {
    "k_l2_dev": "Key Relative L2 Deviation",
    "v_l2_dev": "Value Relative L2 Deviation",
    "kv_l2_dev": "Mean K/V Relative L2 Deviation",
    "k_cos_dev": "Key Cosine Distance (1 - cos)",
    "v_cos_dev": "Value Cosine Distance (1 - cos)",
    "kv_cos_dev": "Mean K/V Cosine Distance (1 - cos)",
}

STATUS_LABELS: Dict[str, str] = {
    "all": "All Tokens",
    "prompt": "Prompt",
    "decoded": "Decoded",
    "masked": "Masked (All)",
    "masked_in_block": "Masked (In-Block)",
    "masked_future": "Masked (Future)",
}

STATUS_COLORS: Dict[str, str] = {
    "all": "#333333",
    "prompt": "#1f77b4",
    "decoded": "#2ca02c",
    "masked": "#d62728",
    "masked_in_block": "#ff7f0e",
    "masked_future": "#9467bd",
}

METHOD_DISPLAY_NAMES: Dict[str, str] = {
    "no-cache": "No-Cache",
    "no_cache": "No-Cache",
    "dkv-cache": "dKV-Cache",
    "dkv_cache": "dKV-Cache",
    "fast-dllm-prefix": "Fast-dLLM (Prefix)",
    "fast_dllm_prefix": "Fast-dLLM (Prefix)",
    "prefix_cache": "Fast-dLLM (Prefix)",
    "fast-dllm-dual": "Fast-dLLM (Dual)",
    "fast_dllm_dual": "Fast-dLLM (Dual)",
    "dual_cache": "Fast-dLLM (Dual)",
    "elastic-cache": "Elastic-Cache",
    "elastic_cache": "Elastic-Cache",
}

METHOD_COLORS: Dict[str, str] = {
    "no-cache": "#4d4d4d",
    "no_cache": "#4d4d4d",
    "dkv-cache": "#1f77b4",
    "dkv_cache": "#1f77b4",
    "fast-dllm-prefix": "#ff7f0e",
    "fast_dllm_prefix": "#ff7f0e",
    "prefix_cache": "#ff7f0e",
    "fast-dllm-dual": "#d62728",
    "fast_dllm_dual": "#d62728",
    "dual_cache": "#d62728",
    "elastic-cache": "#2ca02c",
    "elastic_cache": "#2ca02c",
}

SYNTHETIC_BANNER_TEXT = "SYNTHETIC TEST DATA — NOT REAL EXPERIMENTAL RESULTS"


def display_method_name(method: str) -> str:
    """Return a clean human-readable display name for a method identifier."""
    return METHOD_DISPLAY_NAMES.get(method, method)


def method_color(method: str, idx: int = 0) -> str:
    """Return a consistent color for a method."""
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    fallback = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    return fallback[idx % len(fallback)]


def slugify(name: str) -> str:
    """Convert a method or identifier into a filesystem-safe slug."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()


def load_runs_tsv(
    runs_tsv: Path | str,
    *,
    status_filter: Optional[str] = "ok",
    task_filter: Optional[str] = None,
    dataset_filter: Optional[str] = None,
    run_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load and validate runs.tsv with optional filtering."""
    path = Path(runs_tsv)
    if not path.exists():
        raise FileNotFoundError(f"runs.tsv not found: {path}")

    df = pd.read_csv(path, sep="\t", dtype={"run_id": str, "task": str, "method": str, "dataset": str, "status": str, "note": str})
    missing_cols = [c for c in RUNS_TSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"runs.tsv at {path} is missing required columns: {missing_cols}")

    for num_col in ("gen_len", "steps", "block", "n_problems", "accuracy", "tokens_per_s", "latency_s", "peak_mem_gb"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df["note"] = df["note"].fillna("")

    if run_ids is not None:
        run_id_set = set(run_ids)
        df = df[df["run_id"].isin(run_id_set)]
    if status_filter is not None:
        df = df[df["status"].str.lower() == status_filter.lower()]
    if task_filter is not None:
        df = df[df["task"].astype(str) == str(task_filter)]
    if dataset_filter is not None:
        df = df[df["dataset"].str.lower() == dataset_filter.lower()]

    return df.reset_index(drop=True)


def load_run_metrics(run_dir: Path | str) -> Dict[str, Any]:
    """Load metrics.json for a single run if present; returns empty dict if absent."""
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.exists():
        return {}
    with metrics_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {metrics_path}, got {type(data).__name__}")
    return data


def load_deviation_records(run_dir: Path | str) -> pd.DataFrame:
    """
    Load step x layer x token_status deviation records for a run.

    Supports (in priority order):
      1. deviation_records.jsonl
      2. deviation_records.json
      3. deviation_records.csv
    """
    run_path = Path(run_dir)
    jsonl_path = run_path / "deviation_records.jsonl"
    json_path = run_path / "deviation_records.json"
    csv_path = run_path / "deviation_records.csv"

    records: List[Dict[str, Any]]
    if jsonl_path.exists():
        records = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"Line {line_num} in {jsonl_path} is not a JSON object")
                records.append(obj)
        df = pd.DataFrame(records)
    elif json_path.exists():
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "records" in payload:
            records = payload["records"]
        elif isinstance(payload, list):
            records = payload
        else:
            raise ValueError(f"Unexpected JSON structure in {json_path}")
        df = pd.DataFrame(records)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(
            f"No deviation records file found in {run_path} "
            f"(checked deviation_records.jsonl, .json, .csv)"
        )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "problem_id",
                "step",
                "layer",
                "token_status",
                "num_tokens",
                "k_l2_dev",
                "k_cos_dev",
                "v_l2_dev",
                "v_cos_dev",
                "kv_l2_dev",
                "kv_cos_dev",
            ]
        )

    required = {"step", "layer", "token_status", "k_l2_dev", "k_cos_dev", "v_l2_dev", "v_cos_dev"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Deviation records in {run_path} missing columns: {sorted(missing)}")

    if "problem_id" not in df.columns:
        df["problem_id"] = 0
    if "num_tokens" not in df.columns:
        df["num_tokens"] = np.nan

    df["step"] = pd.to_numeric(df["step"], errors="raise").astype(int)
    df["layer"] = pd.to_numeric(df["layer"], errors="raise").astype(int)
    for col in ("k_l2_dev", "k_cos_dev", "v_l2_dev", "v_cos_dev"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["kv_l2_dev"] = 0.5 * (df["k_l2_dev"] + df["v_l2_dev"])
    df["kv_cos_dev"] = 0.5 * (df["k_cos_dev"] + df["v_cos_dev"])
    return df


def load_per_problem_outcomes(run_dir: Path | str) -> Tuple[pd.DataFrame, bool]:
    """
    Load per-problem correctness outcomes for a run.

    Checks (in priority order):
      1. per_problem.json (either list of dicts or {"problems": [...], "synthetic": bool})
      2. predictions.jsonl (one JSON object per line with problem_id/index and correct)
      3. metrics.json["per_problem"]

    Returns:
      (df with columns ['problem_id', 'correct'], is_synthetic_flag)
    """
    run_path = Path(run_dir)
    is_synth = False
    rows: Optional[List[Dict[str, Any]]] = None

    per_prob_path = run_path / "per_problem.json"
    preds_path = run_path / "predictions.jsonl"
    metrics_path = run_path / "metrics.json"

    if per_prob_path.exists():
        with per_prob_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            is_synth = bool(payload.get("synthetic", False))
            rows = payload.get("problems", payload.get("per_problem"))
        elif isinstance(payload, list):
            rows = payload
    elif preds_path.exists():
        rows = []
        with preds_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("synthetic"):
                    is_synth = True
                rows.append(obj)
    elif metrics_path.exists():
        metrics = load_run_metrics(run_path)
        is_synth = bool(metrics.get("synthetic", False))
        if isinstance(metrics.get("per_problem"), list):
            rows = metrics["per_problem"]

    if rows is None:
        raise FileNotFoundError(
            f"No per-problem outcomes found in {run_path} "
            f"(checked per_problem.json, predictions.jsonl, metrics.json['per_problem'])"
        )

    normalized: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        pid = r.get("problem_id", r.get("index", idx))
        if "correct" not in r:
            raise ValueError(f"Per-problem record missing 'correct' field in {run_path}: {r}")
        normalized.append({
            "problem_id": pid,
            "correct": bool(r["correct"]),
        })

    df = pd.DataFrame(normalized)
    if df.empty:
        return pd.DataFrame(columns=["problem_id", "correct"]), is_synth
    return df, is_synth


def is_synthetic_input(
    runs_df: Optional[pd.DataFrame] = None,
    run_dirs: Optional[Iterable[Path | str]] = None,
    metrics_list: Optional[Iterable[Dict[str, Any]]] = None,
    extra_flags: Iterable[bool] = (),
) -> bool:
    """Detect whether any input source is marked as synthetic test data."""
    if any(extra_flags):
        return True

    if runs_df is not None and not runs_df.empty:
        if runs_df["run_id"].astype(str).str.lower().str.startswith("synthetic").any():
            return True
        if runs_df["note"].astype(str).str.lower().str.contains("synthetic").any():
            return True

    if metrics_list is not None:
        for m in metrics_list:
            if m and bool(m.get("synthetic", False)):
                return True

    if run_dirs is not None:
        for rd in run_dirs:
            rd_path = Path(rd)
            if "synthetic" in str(rd_path).lower():
                return True
            metrics = load_run_metrics(rd_path)
            if bool(metrics.get("synthetic", False)):
                return True
            per_prob = rd_path / "per_problem.json"
            if per_prob.exists():
                with per_prob.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict) and bool(payload.get("synthetic", False)):
                    return True

    return False


def guard_output_dir(
    output_dir: Path | str,
    is_synthetic: bool,
    repo_root: Optional[Path] = None,
) -> Path:
    """
    Ensure synthetic outputs can NEVER be written into repo `figures/` or `results/`
    (enforces program.md Hard Rule 10).
    """
    out_path = Path(output_dir).resolve()
    root = (repo_root or REPO_ROOT).resolve()

    if is_synthetic:
        for forbidden_name in ("figures", "results"):
            forbidden = (root / forbidden_name).resolve()
            if out_path == forbidden or forbidden in out_path.parents:
                raise ValueError(
                    f"Refusing to write SYNTHETIC test outputs to '{out_path}' "
                    f"(inside '{forbidden}'). Per program.md Rule 10, synthetic data "
                    f"must never be written to results/ or figures/. Use a temporary "
                    f"directory (e.g. pytest tmp_path)."
                )

    out_path.mkdir(parents=True, exist_ok=True)
    return out_path


def add_synthetic_watermark(fig) -> None:
    """Add a clear watermark and top banner to matplotlib figures built from synthetic data."""
    fig.text(
        0.5,
        0.995,
        SYNTHETIC_BANNER_TEXT,
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#b00020",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffe6e6", "edgecolor": "#b00020", "alpha": 0.9},
    )
    fig.text(
        0.5,
        0.5,
        "SYNTHETIC",
        ha="center",
        va="center",
        fontsize=44,
        fontweight="bold",
        color="#b00020",
        alpha=0.10,
        rotation=25,
    )


def synthetic_markdown_banner() -> str:
    """Markdown warning header prepended to tables generated from synthetic data."""
    return (
        f"> **WARNING: {SYNTHETIC_BANNER_TEXT}.**\n"
        "> Do not copy these numbers into reports, posters, or `notes/`.\n\n"
    )
