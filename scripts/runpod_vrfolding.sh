#!/usr/bin/env bash
# Stage the VR-Folding `folding` split on a RunPod/cluster box and run the ingest.
# Part of 298-71. This ingest is CPU-only (numpy/scipy/zarr) — NO GPU needed, so
# pick the cheapest pod with a big volume, not a GPU box.
#
# Requirements on the pod:
#   * a persistent volume with >=350 GB free (137.8 GB zip + 137.8 GB unzip + room)
#   * root (for apt) or git-lfs/unzip/python3-venv already present
#
# Usage (run from inside the repo on the pod):
#   bash scripts/runpod_vrfolding.sh
# Tunables (env):
#   VR_DATA_DIR  where to clone+stage the HF dataset   (default: /workspace/vr-folding-data)
#   VR_VENV      CPU venv for the ingest               (default: /opt/vr)
#   VR_HAND      end-effector hand                     (default: right)
#   VR_SUBSET    compact hand/grip-only zarr to emit   (default: /workspace/vrfolding-handpose.zarr)
#
# The run also emits a <1 GB hand_pose+grip subset (point clouds/meshes dropped).
# Upload that to HF and all future re-ingests run on Colab/a laptop — the 275 GB
# unzip is a one-time RunPod cost.
#
# NOTE: unverified runbook — authored without access to the 137.8 GB data or a
# pod. Expect to tune field names / the euler convention on first real run; if
# pass_rate is low or rotations look wrong, report the zarr array names.
set -euo pipefail

DATASET_URL="https://huggingface.co/datasets/ZohebW/vr-folding-data"
VR_DATA_DIR="${VR_DATA_DIR:-/workspace/vr-folding-data}"
VR_VENV="${VR_VENV:-/opt/vr}"
VR_HAND="${VR_HAND:-right}"
VR_SUBSET="${VR_SUBSET:-/workspace/vrfolding-handpose.zarr}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
test -f "$REPO_ROOT/pyproject.toml" || { echo "run from inside the zupa repo" >&2; exit 1; }

echo "== disk check (need >=350 GB free) =="
df -h "$(dirname "$VR_DATA_DIR")"

echo "== deps =="
if ! command -v git-lfs >/dev/null; then
  (apt-get update && apt-get install -y git git-lfs unzip python3-venv) || {
    echo "install git-lfs, unzip, python3-venv manually and re-run" >&2; exit 1; }
fi
git lfs install

echo "== clone (pointers only) + pull ONLY the folding split (~137.8 GB) =="
if [ ! -d "$VR_DATA_DIR/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone "$DATASET_URL" "$VR_DATA_DIR"
fi
cd "$VR_DATA_DIR/data/folding"
git lfs pull --include="folding_dataset.z*"       # NOT the full 501 GB

echo "== merge 269 parts + unzip =="
if [ ! -f folding_dataset.zip ]; then
  cat folding_dataset.z* > folding_dataset.zip
fi
unzip -n folding_dataset.zip

echo "== locate the zarr root (dir containing .zgroup) =="
ZARR="$(dirname "$(find "$PWD" -name .zgroup | head -1)")"
test -n "$ZARR" || { echo "no .zgroup found after unzip" >&2; exit 1; }
echo "zarr root: $ZARR"

echo "== CPU venv for the ingest =="
test -x "$VR_VENV/bin/python" || python3 -m venv "$VR_VENV"
"$VR_VENV/bin/pip" install -q --upgrade pip
"$VR_VENV/bin/pip" install -q numpy scipy zarr pyyaml

echo "== ingest -> data/manifests/vrfolding.json  (+ emit compact subset) =="
cd "$REPO_ROOT"
PYTHONPATH=. "$VR_VENV/bin/python" scripts/ingest_vrfolding.py \
  --input "$ZARR" --hand "$VR_HAND" --emit-subset "$VR_SUBSET"

echo
echo "== Push the <1 GB subset to HF so future ingests skip RunPod entirely: =="
echo "   huggingface-cli upload ZohebW/vr-folding-handpose '$VR_SUBSET' --repo-type dataset"
echo
echo "== DONE. Review the manifest, then commit ONLY it: =="
echo "   cat data/manifests/vrfolding.json"
echo "   git add data/manifests/vrfolding.json"
echo "   git commit -m '298-71: ingest real VR-Folding folding split (manifest). Closes 298-71'"
echo "   git push origin zoheb      # needs GitHub auth on the pod (gh/token/ssh)"
echo
echo "Reclaim space once happy:  rm -f '$VR_DATA_DIR/data/folding/folding_dataset.zip'"
echo "Then STOP/TERMINATE the pod — the data stays safe in your HF copy."
