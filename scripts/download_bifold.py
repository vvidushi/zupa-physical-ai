"""Prepare + verify the BiFold raw dataset drop. Workflow §3.2 row 3 (download).

BiFold is related work with its own data terms (ZUPA plan [R11]/[S17]); its
release is **not** a scripted public download, so this helper does not blind-pull
from a URL. It:

  - creates data/raw/bifold/ (gitignored),
  - points at the official source so acquisition is reproducible,
  - verifies what you dropped there and prints the checksum to record in the
    manifest.

Source:
  Paper : BiFold (Barbany et al.) — https://arxiv.org/abs/2501.16458
  Code  : https://github.com/Barbany/bifold

After placing the annotation file(s) under data/raw/bifold/, run:
  python scripts/ingest_bifold.py --input data/raw/bifold/
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from zupa.models.m3_hier.bifold import sha256_of  # noqa: E402

RAW = REPO_ROOT / "data" / "raw" / "bifold"
PAPER = "https://arxiv.org/abs/2501.16458"
CODE = "https://github.com/Barbany/bifold"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    files = [p for p in RAW.rglob("*") if p.is_file()]

    print(f"BiFold raw dir: {RAW}")
    print(f"  paper: {PAPER}")
    print(f"  code : {CODE}")

    if not files:
        print("\nEMPTY. Obtain BiFold annotations per the source above (observe its")
        print("data terms), place them here, then re-run this script to checksum them.")
        return 1

    print(f"\nfound {len(files)} file(s):")
    for p in sorted(files):
        print(f"  {p.relative_to(RAW)}  ({p.stat().st_size} bytes)")
    print(f"\nsha256(dir) = {sha256_of(RAW)}")
    print("\nNext: python scripts/ingest_bifold.py --input data/raw/bifold/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
