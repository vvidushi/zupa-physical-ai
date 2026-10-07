"""Ingest BiFold -> data/processed/dsl/*.jsonl via the DSL parser. Workflow §3.2 row 3.

Pipeline:
  1. load + normalize raw BiFold annotations (format-adaptive; see
     zupa.models.m3_hier.bifold),
  2. parse each sentence to a `DSLProgram` (or an explicit rejection),
  3. write `(video_segment, subgoal_sequence)` pairs to data/processed/dsl/,
  4. report the parse rate — the 298A gate is >=90% parse-or-explicit-reject,
  5. record source + sha256 + stats in data/manifests/bifold.json.

Done when (WORKFLOW §3.2): ">=90% of BiFold sentences parse to valid DSL or are
explicitly rejected." Data is never committed (README ground rule 4); only the
manifest under data/manifests/ is.

Usage:
    # real data (auto-detect fields):
    python scripts/ingest_bifold.py --input data/raw/bifold/annotations.json
    # override the field mapping if auto-detect misses:
    python scripts/ingest_bifold.py --input data/raw/bifold/ \
        --text-field language.instruction --segment-field clip_id
    # runnable before the download lands:
    python scripts/ingest_bifold.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # runnable without `pip install -e .`

from zupa.models.m3_hier.bifold import load_bifold, sha256_of
from zupa.models.m3_hier.parser import parse_sentence

DSL_OUT = REPO_ROOT / "data" / "processed" / "dsl"
MANIFEST = REPO_ROOT / "data" / "manifests" / "bifold.json"
DEFAULT_RAW = REPO_ROOT / "data" / "raw" / "bifold"

# A small in-vocabulary corpus so the pipeline is runnable before the real
# BiFold download lands. Replace with the real annotations via --input.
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


def _to_pairs(records: list[dict], skipped: int = 0) -> tuple[list[dict], dict]:
    """Parse each record's sentence; build output pairs + a stats summary.

    `records` are normalized {segment, sentence} dicts. `skipped` counts raw
    records that had no usable text (reported, not silently dropped).
    """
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
        "skipped_no_text": skipped,
        "parse_rate": (len(pairs) / n) if n else 0.0,
        "gate_pass": (len(pairs) / n) >= 0.90 if n else False,
        "rejections": rejected,
    }
    return pairs, stats


def _write_outputs(pairs: list[dict], stats: dict, source: str, checksum: str | None) -> None:
    DSL_OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    out_file = DSL_OUT / "bifold.jsonl"
    with open(out_file, "w") as f:
        f.writelines(json.dumps(pair) + "\n" for pair in pairs)

    manifest = {
        "source": source,
        "sha256": checksum,
        "date_obtained": datetime.now(tz=timezone.utc).date().isoformat(),
        "produced_file": str(out_file.relative_to(REPO_ROOT)),
        "stats": {k: v for k, v in stats.items() if k != "rejections"},
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", "--annotations", type=Path, dest="input",
                    help="BiFold annotations file (.json/.jsonl) or directory")
    ap.add_argument("--text-field", help="override text field (dotted path ok, e.g. language.instruction)")
    ap.add_argument("--segment-field", help="override segment-id field (dotted path ok)")
    ap.add_argument("--self-test", action="store_true", help="run on the built-in sample corpus")
    args = ap.parse_args()

    checksum: str | None = None
    skipped = 0

    if args.self_test or args.input is None:
        records = [{"segment": f"sample_{i}", "sentence": s}
                   for i, s in enumerate(_SAMPLE_CORPUS)]
        source = "sample_corpus"
    else:
        if not args.input.exists():
            print(f"ERROR: {args.input} not found. "
                  f"Download BiFold first: python scripts/download_bifold.py", file=sys.stderr)
            return 2
        records, skipped = load_bifold(args.input, args.text_field, args.segment_field)
        try:
            source = str(args.input.resolve().relative_to(REPO_ROOT))
        except ValueError:
            source = str(args.input)  # input lives outside the repo
        checksum = sha256_of(args.input)
        if not records:
            print(f"ERROR: no usable records from {args.input} "
                  f"(skipped {skipped} with no text). Try --text-field.", file=sys.stderr)
            return 2

    pairs, stats = _to_pairs(records, skipped)
    _write_outputs(pairs, stats, source, checksum)

    print(f"total={stats['total']} parsed={stats['parsed']} "
          f"rejected={stats['rejected']} skipped_no_text={stats['skipped_no_text']} "
          f"rate={stats['parse_rate']:.1%} gate_pass={stats['gate_pass']}")
    for rej in stats["rejections"][:20]:
        print(f"  REJECT: {rej['reason']}")
    if len(stats["rejections"]) > 20:
        print(f"  ... and {len(stats['rejections']) - 20} more (see parse widening TODO)")
    return 0 if stats["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
