#!/usr/bin/env bash
# Clone third-party repositories into third_party/ and checkout exact commits recorded in notes/log.md.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
THIRD_PARTY_DIR="${REPO_ROOT}/third_party"

mkdir -p "${THIRD_PARTY_DIR}"

# name|url|commit
REPOS=(
    "d2Cache|https://github.com/Kamichanw/d2Cache|dc6badb02ce01404f5b75bd122c2ade5c92eda57"
    "dKV-Cache|https://github.com/horseee/dKV-Cache|49a76fcc43b744ec2d960137f216e419317138b1"
    "Fast-dLLM|https://github.com/NVlabs/Fast-dLLM|a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"
    "Elastic-Cache|https://github.com/VILA-Lab/Elastic-Cache|1960d8fc6231205a1ae4ebba3898d475e339f7e1"
    "LLaDA|https://github.com/ML-GSAI/LLaDA|9182493720ed723ef8031210d85959364e51cbe0"
)

echo "Fetching third-party repositories into ${THIRD_PARTY_DIR}..."

for entry in "${REPOS[@]}"; do
    IFS="|" read -r name url commit <<< "${entry}"
    target_dir="${THIRD_PARTY_DIR}/${name}"

    if [[ ! -d "${target_dir}/.git" ]]; then
        echo "Cloning ${name} from ${url}..."
        if ! git clone "${url}" "${target_dir}"; then
            echo "ERROR: Failed to clone ${name} from ${url}." >&2
            echo "If the compute node has no internet access, repositories must be fetched on a node with outbound network connectivity." >&2
            exit 1
        fi
    fi

    current_commit="$(git -C "${target_dir}" rev-parse HEAD 2>/dev/null || true)"
    if [[ "${current_commit}" != "${commit}" ]]; then
        echo "Checking out ${commit} for ${name}..."
        if ! git -C "${target_dir}" checkout -q "${commit}" 2>/dev/null; then
            echo "Commit ${commit} not found locally for ${name}, fetching from origin..."
            if ! git -C "${target_dir}" fetch origin; then
                echo "ERROR: Failed to fetch origin for ${name}." >&2
                echo "If the compute node has no internet access, repositories must be updated on a node with outbound network connectivity." >&2
                exit 1
            fi
            if ! git -C "${target_dir}" checkout -q "${commit}"; then
                echo "ERROR: Could not checkout commit ${commit} in ${name}." >&2
                exit 1
            fi
        fi
    fi

    verified_commit="$(git -C "${target_dir}" rev-parse HEAD)"
    echo "Verified ${name} at commit ${verified_commit}"
done

echo "All third-party repositories verified successfully."
