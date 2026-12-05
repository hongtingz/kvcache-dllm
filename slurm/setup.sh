#!/usr/bin/env bash
#SBATCH --account=henaolab
#SBATCH --partition=gpu-common
#SBATCH --gres=gpu:5000_ada:1
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=setup
#SBATCH --output=slurm/setup-%j.out
#SBATCH --error=slurm/setup-%j.err

# Setup script for kvcache-dllm on Duke Compute Cluster (DCC).
# Clones third-party repos, creates uv virtual environment, installs requirements,
# verifies GPU / CUDA / PyTorch, runs pytest, and downloads LLaDA-8B-Instruct.

set -euo pipefail

REPO_DIR="/work/hz365/kvcache-dllm"
if [[ -d "${REPO_DIR}" ]]; then
    cd "${REPO_DIR}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/program.md" ]]; then
    REPO_DIR="${SLURM_SUBMIT_DIR}"
    cd "${REPO_DIR}"
else
    REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "${REPO_DIR}"
fi

export HF_HOME="/work/hz365/hf_cache"
export UV_CACHE_DIR="/work/hz365/uv_cache"
export TMPDIR="/work/hz365/tmp"
mkdir -p "${HF_HOME}" "${UV_CACHE_DIR}" "${TMPDIR}"

export PATH="${HOME}/.local/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

check_network() {
    local target="${1:-https://github.com}"
    if ! curl -Is --connect-timeout 5 "${target}" >/dev/null 2>&1; then
        return 1
    fi
    return 0
}

echo "============================================================"
echo "Job ID       : ${SLURM_JOB_ID:-local}"
echo "Job Name     : ${SLURM_JOB_NAME:-setup}"
echo "Node         : $(hostname)"
echo "Date         : $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Repo Dir     : ${REPO_DIR}"
echo "HF_HOME      : ${HF_HOME}"
echo "UV_CACHE_DIR : ${UV_CACHE_DIR}"
echo "============================================================"

# Check outbound internet connectivity
if check_network "https://github.com"; then
    echo "Outbound internet check: REACHABLE"
else
    echo "WARNING: Outbound internet check FAILED. Compute node may have no direct internet access."
fi

# 1. Fetch third-party repositories
echo "=== Step 1: Running scripts/fetch_third_party.sh ==="
if ! bash scripts/fetch_third_party.sh; then
    echo "ERROR: scripts/fetch_third_party.sh failed." >&2
    if ! check_network "https://github.com"; then
        echo "DIAGNOSIS: The compute node appears to have NO INTERNET ACCESS. Cannot clone or fetch third-party repositories." >&2
    fi
    exit 1
fi

# 2. Create .venv with uv (Python 3.11)
echo "=== Step 2: Creating .venv with uv (Python 3.11) ==="
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: 'uv' executable not found in PATH (${PATH})." >&2
    exit 1
fi

if [[ ! -d "${REPO_DIR}/.venv" ]]; then
    if ! uv venv --python 3.11 "${REPO_DIR}/.venv"; then
        echo "ERROR: 'uv venv --python 3.11' failed." >&2
        if ! check_network "https://github.com"; then
            echo "DIAGNOSIS: The compute node appears to have NO INTERNET ACCESS. uv may have failed while attempting to fetch Python 3.11." >&2
        fi
        exit 1
    fi
else
    echo ".venv already exists at ${REPO_DIR}/.venv; reusing existing virtual environment."
fi

# 3. Install requirements
echo "=== Step 3: Installing requirements.txt with uv ==="
# shellcheck disable=SC1091
source "${REPO_DIR}/.venv/bin/activate"

if ! uv pip install -r requirements.txt; then
    echo "ERROR: 'uv pip install -r requirements.txt' failed." >&2
    if ! check_network "https://pypi.org"; then
        echo "DIAGNOSIS: The compute node appears to have NO INTERNET ACCESS. Cannot download packages from PyPI." >&2
    fi
    exit 1
fi

# 4. Print nvidia-smi and torch.cuda.is_available()
echo "=== Step 4: Printing GPU and CUDA status ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found."
fi

python -c "
import torch
print('PyTorch version :', torch.__version__)
print('CUDA available  :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA version    :', torch.version.cuda)
    print('Device count    :', torch.cuda.device_count())
    print('Device 0 name   :', torch.cuda.get_device_name(0))
    print('Device 0 memory :', f'{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB')
"

# 5. Run pytest tests/
echo "=== Step 5: Running pytest tests/ ==="
pytest tests/

# 6. Download LLaDA-8B-Instruct weights to HF_HOME
echo "=== Step 6: Downloading LLaDA-8B-Instruct weights to HF_HOME ==="
if ! python -c "
import os
import sys
from huggingface_hub import snapshot_download

model_id = 'GSAI-ML/LLaDA-8B-Instruct'
print(f'Starting snapshot_download({model_id}) into HF_HOME={os.environ.get(\"HF_HOME\")}...')
try:
    path = snapshot_download(repo_id=model_id)
    print(f'Successfully downloaded {model_id} to {path}')
except Exception as e:
    print(f'ERROR during snapshot_download: {e}', file=sys.stderr)
    sys.exit(1)
"; then
    echo "ERROR: Failed to download LLaDA-8B-Instruct weights." >&2
    if ! check_network "https://huggingface.co"; then
        echo "DIAGNOSIS: The compute node appears to have NO INTERNET ACCESS. Cannot download Hugging Face model weights." >&2
    fi
    exit 1
fi

echo "============================================================"
echo "setup.sh completed successfully at $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "============================================================"
