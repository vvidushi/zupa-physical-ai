"""Prepare + verify the Flat'n'Fold raw dataset drop. Workflow §3.2 row 1.

Unlike BiFold, Flat'n'Fold IS a public release (Zhuang et al., 2024, CC-BY), so
the blocker is logistics, not permission: the Glasgow repository copy is ~2 TB
behind a "Request data" button, but the authors' GitHub README points at a
direct SharePoint folder that an institutional (e.g. SJSU) Microsoft login can
usually open immediately. This helper does not blind-pull 2 TB; it:

  - creates data/raw/flatnfold/ (gitignored),
  - prints the real acquisition paths so the download is reproducible,
  - verifies whatever you dropped there and prints the checksum for the manifest.

Sources:
  Project : https://cvas-ug.github.io/flat-n-fold
  Code    : https://github.com/cvas-ug/flat-n-fold   (README has the SharePoint link)
  Repo    : https://researchdata.gla.ac.uk/1881       (~2 TB, "Request data")
  Paper   : https://arxiv.org/abs/2409.18297

For perception pretraining we only need the human-demonstration RGB-D + grasp
annotations, which is a fraction of the 2 TB — request that subset, not the
whole archive. After placing files under data/raw/flatnfold/, run:
  python scripts/ingest_flatnfold.py --input data/raw/flatnfold/
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from zupa.data.flatnfold import sha256_of

RAW = REPO_ROOT / "data" / "raw" / "flatnfold"
PROJECT = "https://cvas-ug.github.io/flat-n-fold"
CODE = "https://github.com/cvas-ug/flat-n-fold"
GLASGOW = "https://researchdata.gla.ac.uk/1881"
PAPER = "https://arxiv.org/abs/2409.18297"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    files = [p for p in RAW.rglob("*") if p.is_file()]

    print(f"Flat'n'Fold raw dir: {RAW}")
    print(f"  project : {PROJECT}")
    print(f"  code    : {CODE}  (README -> SharePoint download link)")
    print(f"  repo    : {GLASGOW}  (~2 TB, Request data button)")
    print(f"  paper   : {PAPER}")

    if not files:
        print("\nEMPTY. Flat'n'Fold is a public CC-BY release:")
        print("  1. open the SharePoint link in the GitHub README while signed in")
        print("     with your SJSU Microsoft 365 account (institutional link access);")
        print("  2. for perception you only need the HUMAN-demo RGB-D + grasp")
        print("     annotations subset — not the full 2 TB;")
        print("  3. drop the files here, then re-run this script to checksum them.")
        return 1

    print(f"\nfound {len(files)} file(s):")
    for p in sorted(files)[:50]:
        print(f"  {p.relative_to(RAW)}  ({p.stat().st_size} bytes)")
    print(f"\nsha256(dir) = {sha256_of(RAW)}")
    print("\nNext: python scripts/ingest_flatnfold.py --input data/raw/flatnfold/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
