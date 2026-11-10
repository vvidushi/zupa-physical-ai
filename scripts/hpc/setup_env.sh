#!/usr/bin/env bash
# One-time conda environment setup on SJSU HPC.
#
# Run this ONCE from a login node (NOT inside a Slurm job):
#   bash scripts/hpc/setup_env.sh
#
# Adjust the module names below to match what `module avail` shows on your
# cluster. Common variants: anaconda3, miniconda3, cuda/12.1, etc.
set -euo pipefail

# ── Tunables ──────────────────────────────────────────────────────────────────
# Where the conda env lives. Use scratch or a project dir if $HOME has a quota.
ENV_NAME="${ENV_NAME:-zupa}"
# HPC module names — run `module avail` and update these if they differ.
CONDA_MODULE="${CONDA_MODULE:-anaconda3}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.1}"
# ──────────────────────────────────────────────────────────────────────────────

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
test -f "$REPO_ROOT/pyproject.toml" || { echo "run from repo root" >&2; exit 1; }

echo "== loading modules =="
module load "$CONDA_MODULE"
module load "$CUDA_MODULE"

echo "== creating conda env: $ENV_NAME =="
if conda info --envs | grep -q "^${ENV_NAME} "; then
    echo "env '$ENV_NAME' already exists — updating"
    conda env update -n "$ENV_NAME" -f "$REPO_ROOT/environment.yml" --prune
else
    conda env create -n "$ENV_NAME" -f "$REPO_ROOT/environment.yml"
fi

echo "== installing project in editable mode =="
conda run -n "$ENV_NAME" pip install -e "$REPO_ROOT[models]" --no-deps

echo "== installing training deps (transformers, peft, datasets) =="
conda run -n "$ENV_NAME" pip install \
    "transformers>=4.40" \
    "peft>=0.11" \
    "datasets>=2.19" \
    "accelerate>=0.30" \
    "bitsandbytes>=0.43"

echo "== verifying torch + CUDA =="
conda run -n "$ENV_NAME" python -c "
import torch
print(f'torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  device: {torch.cuda.get_device_name(0)}')
    print(f'  VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo
echo "== done. Activate with: =="
echo "   module load $CONDA_MODULE $CUDA_MODULE"
echo "   conda activate $ENV_NAME"
