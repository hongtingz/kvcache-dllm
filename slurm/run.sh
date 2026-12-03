#!/usr/bin/env bash
#SBATCH --job-name=kvcache-dllm
#SBATCH --partition=gpu-common
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm/slurm-%j.out
#SBATCH --error=slurm/slurm-%j.err

# Duke Compute Cluster (DCC) job runner for kvcache-dllm.
#
# Usage:
#   sbatch slurm/run.sh <command> [args...]
#
# Examples:
#   sbatch slurm/run.sh python -m pytest tests/
#   sbatch slurm/run.sh python src/run_eval.py --config configs/shared.yaml
#
# If invoked with no command arguments, prints machine/GPU/environment info
# (useful for Task 0.1 environment verification).

set -euo pipefail

# Move to repository root (SLURM_SUBMIT_DIR when submitted from repo root,
# otherwise resolve relative to this script's location).
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/program.md" ]]; then
    REPO_DIR="${SLURM_SUBMIT_DIR}"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${REPO_DIR}"

# Configure Hugging Face and uv caches under /work (Duke DCC scratch space).
# Never download model weights or caches into $HOME.
WORK_USER_DIR="${WORK_DIR:-/work/${USER}}"
if [[ "${WORK_USER_DIR}" != /work/* ]]; then
    echo "ERROR: WORK_DIR must be under /work, got '${WORK_USER_DIR}'." >&2
    exit 1
fi

export HF_HOME="${WORK_USER_DIR}/hf_cache"
export UV_CACHE_DIR="${WORK_USER_DIR}/uv_cache"
export TMPDIR="${WORK_USER_DIR}/tmp"
mkdir -p "${HF_HOME}" "${UV_CACHE_DIR}" "${TMPDIR}"

# Activate project uv virtual environment.
if [[ ! -f "${REPO_DIR}/.venv/bin/activate" ]]; then
    echo "ERROR: ${REPO_DIR}/.venv/bin/activate not found." >&2
    echo "Create it first with: uv venv .venv && uv pip install -r requirements.txt" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "${REPO_DIR}/.venv/bin/activate"

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "Job ID       : ${SLURM_JOB_ID:-local}"
echo "Job Name     : ${SLURM_JOB_NAME:-kvcache-dllm}"
echo "Node         : $(hostname)"
echo "Date         : $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Repo Dir     : ${REPO_DIR}"
echo "Python       : $(which python) ($(python --version 2>&1))"
echo "HF_HOME      : ${HF_HOME}"
echo "UV_CACHE_DIR : ${UV_CACHE_DIR}"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
    echo "WARNING: nvidia-smi not found (no GPU detected)."
fi

echo "Disk free (repo & /work):"
df -h "${REPO_DIR}" "${WORK_USER_DIR}"

if [[ $# -eq 0 ]]; then
    echo "No command specified; running PyTorch/CUDA environment check."
    python -c "import torch; print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available(), 'cuda_version:', torch.version.cuda)"
    echo "Usage: sbatch slurm/run.sh <command> [args...]"
    exit 0
fi

echo "Running command: $*"
exec "$@"
