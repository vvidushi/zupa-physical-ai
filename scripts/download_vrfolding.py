"""Prepare + verify the VR-Folding raw dataset drop. Workflow §3.2 row 2.

VR-Folding (GarmentTracking, CVPR 2023) is a public (MIT) Hugging Face dataset
stored in zarr. The 09/18 "already downloaded" copy was never located (Linear
"Locate the VR-Folding copy", Urgent), so this is a re-download helper. It
creates data/raw/vrfolding/ (gitignored), prints the exact runbook, and
checksums whatever you stage for the manifest.

Sources:
  Dataset : https://huggingface.co/datasets/robotflow/garment-tracking  (zarr, MIT)
  Code    : https://github.com/xiaoxiaoxh/GarmentTracking
  Paper   : GarmentTracking, CVPR 2023

SIZE REALITY: the `folding` split is ~137.8 GB across 269 `.z*` parts (measured
from the LFS pointers, not the ~80 GB the minutes assumed). With the unzip you
need ~275 GB, so stage it on RunPod/cluster scratch, NOT a laptop (team Rule 10).

Re-download runbook (on a >=300 GB box):
  git lfs install
  GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/robotflow/garment-tracking
  cd garment-tracking/data/folding
  git lfs pull --include="folding_dataset.z*"   # the 137.8 GB
  cat folding_dataset.z* > folding_dataset.zip  # merge 269 parts
  unzip folding_dataset.zip                      # -> the real zarr store

Then ingest (real schema is auto-detected: per-frame groups, 25-joint hands,
euler, grasp-by-grip-vertex-id; one hand reduced to a wrist end-effector):
  python scripts/ingest_vrfolding.py --input <unzipped-zarr> --hand right
Commit only the updated data/manifests/vrfolding.json; raw/processed stay
gitignored.

Tip: rather than download-then-reupload, duplicate the dataset server-side into a
team HF namespace (MIT permits it; keep attribution) and pull from there.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from zupa.data.vrfolding import sha256_of

RAW = REPO_ROOT / "data" / "raw" / "vrfolding"
DATASET = "https://huggingface.co/datasets/robotflow/garment-tracking"
CODE = "https://github.com/xiaoxiaoxh/GarmentTracking"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    files = [p for p in RAW.rglob("*") if p.is_file()]

    print(f"VR-Folding raw dir: {RAW}")
    print(f"  dataset : {DATASET}  (zarr, MIT; folding split ~137.8 GB / 269 .z* parts)")
    print(f"  code    : {CODE}")

    if not files:
        print("\nEMPTY. The 09/18 copy was never located — re-download on RunPod/cluster")
        print("scratch (~275 GB with unzip, NOT a laptop); see this file's docstring for")
        print("the runbook. Stage the unzipped zarr here, then re-run to checksum it.")
        return 1

    print(f"\nfound {len(files)} file(s) (showing first 20):")
    for p in sorted(files)[:20]:
        print(f"  {p.relative_to(RAW)}  ({p.stat().st_size} bytes)")
    print(f"\nsha256(dir) = {sha256_of(RAW)}")
    print("\nNext: python scripts/ingest_vrfolding.py --input data/raw/vrfolding/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
