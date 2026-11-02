#!/usr/bin/env bash
set -euo pipefail

# Run on Linux with an NVIDIA GPU. Source and data live under ignored data/raw/.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/data/raw/ditto_upstream"
FLOWCONTROL="$ROOT/data/raw/ditto_flowcontrol"
ENV_NAME="${DITTO_ENV_NAME:-ditto-repro}"
TORCH_INDEX="${DITTO_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"

command -v nvidia-smi >/dev/null || { echo 'NVIDIA driver is required.' >&2; exit 1; }
command -v conda >/dev/null || { echo 'Install Miniconda first.' >&2; exit 1; }
command -v git >/dev/null || { echo 'Git is required.' >&2; exit 1; }
mkdir -p "$ROOT/data/raw"

if [[ ! -d "$UPSTREAM/.git" ]]; then
  git clone https://github.com/robot-learning-freiburg/DITTO.git "$UPSTREAM"
fi
if [[ ! -d "$FLOWCONTROL/.git" ]]; then
  git clone --branch RAFT_package https://github.com/SuperN1ck/flowcontrol.git "$FLOWCONTROL"
fi
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda install -y -n "$ENV_NAME" -c conda-forge libstdcxx-ng
conda run -n "$ENV_NAME" python -m pip install torch torchvision torchaudio --index-url "$TORCH_INDEX"
conda run -n "$ENV_NAME" python -m pip install -e "$FLOWCONTROL"
conda run -n "$ENV_NAME" python -m pip install -r "$UPSTREAM/requirements.txt"
conda run -n "$ENV_NAME" python -m pip install -e "$UPSTREAM"
conda run -n "$ENV_NAME" python -m pip install -e "$ROOT"

echo "Upstream DITTO commit: $(git -C "$UPSTREAM" rev-parse HEAD)"
echo "Environment: $ENV_NAME"
