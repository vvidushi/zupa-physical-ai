"""Ingest BiFold -> data/processed/dsl/*.jsonl via the DSL parser. Workflow §3.2 row 3.

BiFold ships templated language annotations paired with video segments. This
script:

  1. reads BiFold annotation records (sentence + video-segment reference),
  2. parses each sentence to a `DSLProgram` (or an explicit rejection),
  3. writes `(video_segment, subgoal_sequence)` pairs to data/processed/dsl/,
  4. reports the parse rate — the 298A gate is >=90% parse-or-explicit-reject.

Done when (WORKFLOW §3.2): ">=90% of BiFold sentences parse to valid DSL or are
explicitly rejected." Data is never committed (README ground rule 4); only the
manifest under data/manifests/ is.

Usage:
    python scripts/ingest_bifold.py --annotations data/raw/bifold/annotations.jsonl
    python scripts/ingest_bifold.py --self-test     # run on a built-in sample corpus
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # runnable without `pip install -e .`

from zupa.models.m3_hier.parser import parse_rate, parse_sentence  # noqa: E402
DSL_OUT = REPO_ROOT / "data" / "processed" / "dsl"
MANIFEST = REPO_ROOT / "data" / "manifests" / "bifold.json"

# A small in-vocabulary corpus so the pipeline is runnable before the real
# BiFold download lands. Replace with the real annotations via --annotations.
_SAMPLE_CORPUS = [
    "Grasp the top-left corner and fold it to the bottom-right corner.",
    "Pick up the left sleeve with the left hand, then fold it over the centerline.",
    "Fold the right sleeve to the center, then smooth the garment.",
    "Grab the collar and fold it down to the hem, then release.",
    "Smooth the garment.",
    "Fold the top-left corner along fold line 0.",
    "Hold the right shoulder and bring it to the left shoulder.",
    "Grasp the bottom-left corner, fold to the top-right corner, and release the gripper.",
]


def _read_annotations(path: Path) -> list[dict]:
    """Read BiFold annotations as JSONL records.

    Expected minimal schema per line: {"segment": <id/ref>, "sentence": <str>}.
    Extra keys are preserved and carried through to the output pair.
    """
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _to_pairs(records: list[dict]) -> tuple[list[dict], dict]:
    """Parse each record's sentence; build output pairs + a stats summary."""
    pairs: list[dict] = []
    rejected: list[dict] = []
    for rec in records:
        sentence = rec.get("sentence", "")
        result = parse_sentence(sentence)
        if result.ok:
            pairs.append({
                "segment": rec.get("segment"),
                "sentence": sentence,
                "subgoals": result.program.to_dicts(),
            })
        else:
            rejected.append({"sentence": sentence, "reason": result.reason})

    n = len(records)
    stats = {
        "total": n,
        "parsed": len(pairs),
        "rejected": len(rejected),
        "parse_rate": (len(pairs) / n) if n else 0.0,
        "gate_pass": (len(pairs) / n) >= 0.90 if n else False,
        "rejections": rejected,
    }
    return pairs, stats


def _write_outputs(pairs: list[dict], stats: dict, source: str) -> None:
    DSL_OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    out_file = DSL_OUT / "bifold.jsonl"
    with open(out_file, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")

    manifest = {
        "source": source,
        "date_obtained": date.today().isoformat(),
        "produced_file": str(out_file.relative_to(REPO_ROOT)),
        "stats": {k: v for k, v in stats.items() if k != "rejections"},
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, help="BiFold annotations JSONL")
    ap.add_argument("--self-test", action="store_true", help="run on the built-in sample corpus")
    args = ap.parse_args()

    if args.self_test or args.annotations is None:
        rate, _ = parse_rate(_SAMPLE_CORPUS)
        records = [{"segment": f"sample_{i}", "sentence": s}
                   for i, s in enumerate(_SAMPLE_CORPUS)]
        source = "sample_corpus"
        print(f"[self-test] sample corpus parse rate: {rate:.1%}")
    else:
        records = _read_annotations(args.annotations)
        source = str(args.annotations)

    pairs, stats = _to_pairs(records)
    _write_outputs(pairs, stats, source)

    print(f"total={stats['total']} parsed={stats['parsed']} "
          f"rejected={stats['rejected']} rate={stats['parse_rate']:.1%} "
          f"gate_pass={stats['gate_pass']}")
    for rej in stats["rejections"]:
        print(f"  REJECT: {rej['reason']}")
    return 0 if stats["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
