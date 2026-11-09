"""Prepare + verify the VR-Folding raw dataset drop. Workflow §3.2 row 2.

VR-Folding (Xue et al., GarmentTracking, CVPR 2023) is a public Hugging Face
dataset stored in zarr. It is already downloaded per the 09/18 minutes (~80 GB),
so this helper does not re-pull it; it:

  - creates data/raw/vrfolding/ (gitignored),
  - prints the official source so acquisition is reproducible,
  - verifies what you dropped there and prints the checksum for the manifest.

Sources:
  Dataset : https://huggingface.co/datasets/robotflow/vr-folding   (zarr)
  Code    : https://github.com/xiaoxiaoxh/GarmentTracking
  Paper   : GarmentTracking, CVPR 2023

Download (per the HF README): `git lfs install`, clone the dataset, then merge
the split .zip parts and unzip; everything lands as zarr. Place the unzipped
store under data/raw/vrfolding/, then run:
  python scripts/ingest_vrfolding.py --input data/raw/vrfolding/
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from zupa.data.vrfolding import sha256_of

RAW = REPO_ROOT / "data" / "raw" / "vrfolding"
DATASET = "https://huggingface.co/datasets/robotflow/vr-folding"
CODE = "https://github.com/xiaoxiaoxh/GarmentTracking"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    files = [p for p in RAW.rglob("*") if p.is_file()]

    print(f"VR-Folding raw dir: {RAW}")
    print(f"  dataset : {DATASET}  (zarr; git lfs clone, merge+unzip split .zip)")
    print(f"  code    : {CODE}")

    if not files:
        print("\nEMPTY. VR-Folding is already downloaded per the 09/18 minutes (~80 GB).")
        print("Stage the unzipped zarr store here (cluster scratch, not a laptop),")
        print("then re-run this script to checksum it.")
        return 1

    print(f"\nfound {len(files)} file(s) (showing first 20):")
    for p in sorted(files)[:20]:
        print(f"  {p.relative_to(RAW)}  ({p.stat().st_size} bytes)")
    print(f"\nsha256(dir) = {sha256_of(RAW)}")
    print("\nNext: python scripts/ingest_vrfolding.py --input data/raw/vrfolding/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
