"""Index the locally downloaded Flat'n'Fold T-shirt subset for 298-80.

This creates a *source-index pilot*, not processed Episode records. It reads
ZIP directories and one RGB/depth PNG per session without extracting raw data.
The split is by named garment key inferred from filenames. It is distinct
from the sealed procedure split in configs/splits.yaml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "flatnfold"
MANIFEST = ROOT / "data" / "manifests" / "298-80_flatnfold_tshirt_source_v0.2.json"
REPORT = ROOT / "docs" / "reports" / "298-80_flatnfold_tshirt_eda.md"
VERSION = "0.2-source-index"
SPLIT_SEED = "298-80-flatnfold-tshirt-v0.2"
GARMENT_PATTERN = re.compile(
    r"(?:^|_)(sstshirt|lstshirt|ssshirt|lsshirt|napkin|sweater)_([a-z0-9]+)"
)
TSHIRT_CATEGORIES = frozenset({"sstshirt", "lstshirt"})
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def garment_key(session_name: str) -> str:
    """Keep different operators/takes of the same named garment together."""
    match = GARMENT_PATTERN.search(session_name)
    if match is None:
        raise ValueError(f"Cannot identify garment from session {session_name!r}")
    return "_".join(match.groups())


def split_garments(keys: set[str]) -> dict[str, str]:
    """Deterministic 60/20/20 split, stratified by garment category."""
    by_category: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_category[key.split("_", 1)[0]].append(key)
    result = {}
    for category, items in sorted(by_category.items()):
        ordered = sorted(items, key=lambda key: hashlib.sha256(
            f"{SPLIT_SEED}:{key}".encode()).hexdigest())
        if len(ordered) < 3:
            raise ValueError(f"Need at least three garments in category {category}")
        n_val = max(1, round(len(ordered) * 0.2))
        n_test = max(1, round(len(ordered) * 0.2))
        if n_val + n_test >= len(ordered):
            raise ValueError(f"No train garments left in category {category}")
        for idx, key in enumerate(ordered):
            result[key] = ("val" if idx < n_val else
                           "test" if idx < n_val + n_test else "train")
    return result


def _parts(archive: Path, member: str, kind: str) -> tuple[str, tuple[str, ...]] | None:
    parts = member.split("/")
    if member.startswith("__MACOSX/") or any(part.startswith(".") for part in parts):
        return None
    if kind == "human" and len(parts) >= 2:
        return parts[0], tuple(parts[1:])
    if kind == "robot" and len(parts) >= 3 and parts[0] == archive.stem:
        return parts[1], tuple(parts[2:])
    return None


def _png_shape(zf: ZipFile, member: str) -> list[int]:
    """Read one complete member so ZIP CRC is checked, then inspect PNG IHDR."""
    data = zf.read(member)
    if data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR" or len(data) < 24:
        raise ValueError("invalid PNG signature or IHDR")
    width, height = struct.unpack(">II", data[16:24])
    if width == 0 or height == 0:
        raise ValueError("invalid PNG dimensions")
    return [height, width]


def _capture_span_s(stems: set[str]) -> float | None:
    stamps = [int(stem) for stem in stems if stem.isdecimal() and len(stem) >= 16]
    if len(stamps) < 2:
        return None
    return round((max(stamps) - min(stamps)) / 1e9, 3)


def index_archive(path: Path, repo_root: Path = ROOT) -> tuple[dict, list[dict]]:
    kind = "human" if path.parent.name == "Human_Demonstration" else "robot"
    sessions: dict[str, dict] = defaultdict(lambda: {
        "rgb": set(), "depth": set(), "rgb_members": [], "depth_members": [],
        "has_action_csv": False,
    })
    fingerprint = hashlib.sha256()
    with ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parsed = _parts(path, info.filename, kind)
            if parsed is None:
                continue
            fingerprint.update(
                f"{info.filename}\t{info.file_size}\t{info.CRC:08x}\n".encode())
            session, relative = parsed
            record = sessions[session]
            base = relative[-1]
            if kind == "human":
                # Four sessions use e.g. sstshirt_black_bag_images instead.
                primary_images = relative[0].endswith("bag_images")
                action_name = "tracker_total_zed_modified.csv"
            else:
                primary_images = relative[0] == "bag_top_images"
                action_name = "processed_output.csv"
            if primary_images and len(relative) == 3 and relative[1] == "rgb" \
                    and base.lower().endswith(".png"):
                record["rgb"].add(Path(base).stem)
                record["rgb_members"].append(info.filename)
            elif primary_images and len(relative) == 3 and relative[1] == "depth" \
                    and base.lower().endswith(".png"):
                record["depth"].add(Path(base).stem)
                record["depth_members"].append(info.filename)
            if base == action_name:
                record["has_action_csv"] = True

        output = []
        for session, item in sorted(sessions.items()):
            rgb_member = min(item["rgb_members"], default=None)
            depth_member = min(item["depth_members"], default=None)
            sample_error = None
            try:
                rgb_shape = _png_shape(zf, rgb_member) if rgb_member else None
                depth_shape = _png_shape(zf, depth_member) if depth_member else None
                if rgb_shape is None or depth_shape is None:
                    raise ValueError("missing primary RGB or depth sample")
                if rgb_shape != depth_shape:
                    raise ValueError("sample RGB/depth dimensions differ")
            except (OSError, ValueError, KeyError, BadZipFile) as exc:
                rgb_shape = depth_shape = None
                sample_error = f"{type(exc).__name__}: {exc}"
            output.append({
                "session_id": f"{kind}:{session}",
                "kind": kind,
                "garment_key": garment_key(session),
                "archive": str(path.relative_to(repo_root)),
                "member_root": session if kind == "human" else f"{path.stem}/{session}",
                "rgb_frames": len(item["rgb"]),
                "depth_frames": len(item["depth"]),
                "paired_timestamps": len(item["rgb"] & item["depth"]),
                "rgb_only_timestamps": len(item["rgb"] - item["depth"]),
                "depth_only_timestamps": len(item["depth"] - item["rgb"]),
                "capture_span_s": _capture_span_s(item["rgb"]),
                "has_action_csv": item["has_action_csv"],
                "sample_rgb_hw": rgb_shape,
                "sample_depth_hw": depth_shape,
                "sample_error": sample_error,
            })
    return {
        "path": str(path.relative_to(repo_root)),
        "bytes": path.stat().st_size,
        "zip_index_sha256": fingerprint.hexdigest(),
        "zip_index_note": (
            "Fingerprint of member names, uncompressed sizes and stored CRCs; "
            "not a full archive checksum"
        ),
    }, output


def tshirt_archives(raw: Path) -> list[Path]:
    """Select T-shirt demonstrations, not similarly named shirt archives."""
    return (sorted(raw.glob("Human_Demonstration/human_sstshirt*.zip"))
            + sorted(raw.glob("Robot_Demonstration/robot_sstshirt*.zip"))
            + sorted(raw.glob("Robot_Demonstration/robot_lstshirt*.zip")))


def tshirt_grasp_groups(raw: Path, repo_root: Path = ROOT) -> dict | None:
    """List T-shirt groups in the separate, mixed-garment grasp-point ZIP."""
    path = raw / "Grasping_Point" / "grasp_point.zip"
    if not path.is_file():
        return None
    groups = set()
    with ZipFile(path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if (len(parts) >= 4 and parts[:2] ==
                    ["grasp_point", "grasp_point_merge_downsample"] and
                    parts[2].split("_", 1)[0] in TSHIRT_CATEGORIES):
                groups.add(parts[2])
    return {
        "path": str(path.relative_to(repo_root)),
        "archive_bytes": path.stat().st_size,
        "tshirt_garment_groups": sorted(groups),
        "note": "Mixed-garment archive; not included in demonstration counts or bytes",
    }


def build_index(raw: Path = RAW, repo_root: Path = ROOT) -> dict:
    paths = tshirt_archives(raw)
    if not paths:
        raise FileNotFoundError(f"No T-shirt demonstration archives found under {raw}")
    archives, sessions = [], []
    for path in paths:
        archive, indexed = index_archive(path, repo_root)
        unexpected = [row["session_id"] for row in indexed
                      if row["garment_key"].split("_", 1)[0] not in TSHIRT_CATEGORIES]
        if unexpected:
            raise ValueError(f"Non-T-shirt sessions in {path}: {unexpected}")
        archives.append(archive)
        sessions.extend(indexed)
    ids = [row["session_id"] for row in sessions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate session IDs across archives")
    split_for = split_garments({row["garment_key"] for row in sessions})
    for row in sessions:
        row["split"] = split_for[row["garment_key"]]
    return {
        "version": VERSION,
        "status": "source_index_pilot_not_processed_episode_release",
        "source": "Flat'n'Fold; Zhuang et al. (2025); DOI 10.5525/gla.researchdata.1881",
        "license": "CC BY 4.0",
        "source_url": "https://researchdata.gla.ac.uk/1881/",
        "scope": "locally downloaded human and robot T-shirt demonstrations only",
        "split_scope": (
            "development source index; NOT the sealed procedure split in configs/splits.yaml"
        ),
        "split_method": (
            "SHA-256(seed + garment_key), stratified by garment category, 60/20/20 groups"
        ),
        "split_seed": SPLIT_SEED,
        "archive_integrity": (
            "ZIP member metadata indexed; one RGB and depth PNG read per session "
            "with ZIP CRC verification; full archives not checksummed or decoded"
        ),
        "archives": archives,
        "grasp_point": tshirt_grasp_groups(raw, repo_root),
        "sessions": sessions,
    }


def render_report(index: dict) -> str:
    rows = index["sessions"]
    by_kind = Counter(row["kind"] for row in rows)
    by_category = Counter(row["garment_key"].split("_", 1)[0] for row in rows)
    by_split = Counter(row["split"] for row in rows)
    garments_by_split = {split: len({r["garment_key"] for r in rows if r["split"] == split})
                         for split in ("train", "val", "test")}
    spans = [r["capture_span_s"] for r in rows if r["capture_span_s"] is not None]
    frame_counts = [r["rgb_frames"] for r in rows]
    compressed_bytes = sum(archive["bytes"] for archive in index["archives"])
    lines = [
        "# 298-80 — Flat'n'Fold T-shirt source-index pilot and EDA",
        "",
        f"Release index: `data/manifests/{MANIFEST.name}` (`{index['version']}`).",
        "**Status: partial.** This is an indexed local-source pilot, not a validated",
        "train/validation/test release of processed ZUPA `Episode` records.",
        "",
        "## Source and method",
        "",
        "- Source: [University of Glasgow record](https://researchdata.gla.ac.uk/1881/),",
        "  Zhuang et al. (2025), DOI 10.5525/gla.researchdata.1881, CC BY 4.0.",
        "- Scope: only the locally downloaded human and robot T-shirt demonstration ZIPs",
        "  (`sstshirt` and `lstshirt`). Shirt, napkin, sweater and other categories are",
        "  excluded. The mixed-garment grasp-point ZIP is separate and excluded from",
        "  demonstration counts and compressed bytes.",
        "- Counts below come from ZIP member names; one primary-camera RGB and one depth",
        "  PNG per session were decompressed and CRC-checked. Other frames were not decoded.",
        "- Splits group all sessions of the same filename-derived garment key together,",
        "  stratified by garment category. This *source-data* test split is not the",
        "  project's frozen unseen-procedure test set in `configs/splits.yaml`;",
        "  that file was not changed.",
        "- Rebuild: `python3 scripts/build_298_80_release.py` from the repository root.",
        "- Raw ZIPs remain local and ignored by Git. The manifest contains paths and",
        "  ZIP-index fingerprints, **not** full-archive SHA-256 hashes.",
        "",
        "## Observed inventory",
        "",
        (f"- Archives indexed: {len(index['archives'])}; compressed ZIP bytes: "
         f"{compressed_bytes:,} ({compressed_bytes / 2**30:.1f} GiB)."),
        f"- Sessions: {len(rows)} (human {by_kind['human']}; robot {by_kind['robot']}).",
        f"- Named garment groups: {len({r['garment_key'] for r in rows})}.",
        (f"- Primary RGB frames: {sum(r['rgb_frames'] for r in rows):,}; depth frames: "
         f"{sum(r['depth_frames'] for r in rows):,}; exact timestamp pairs: "
         f"{sum(r['paired_timestamps'] for r in rows):,}."),
        (f"- Unpaired primary-camera timestamps: RGB-only "
         f"{sum(r['rgb_only_timestamps'] for r in rows):,}, depth-only "
         f"{sum(r['depth_only_timestamps'] for r in rows):,}."),
        (f"- Sessions with the expected action CSV: "
         f"{sum(r['has_action_csv'] for r in rows)}/{len(rows)}."),
        (f"- Sessions with a failed/missing sampled RGB-D read: "
         f"{sum(r['sample_error'] is not None for r in rows)}/{len(rows)}."),
        (f"- T-shirt groups in separate grasp-point ZIP: "
         f"{len(index['grasp_point']['tshirt_garment_groups']) if index['grasp_point'] else 0}"
         " (not demonstration sessions)."),
        "",
        ("| Source kind | Sessions | RGB frames | Depth frames | Exact pairs | "
         "RGB-only | Depth-only |"),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in ("human", "robot"):
        subset = [r for r in rows if r["kind"] == kind]
        lines.append(
            f"| {kind} | {len(subset)} | {sum(r['rgb_frames'] for r in subset):,} | "
            f"{sum(r['depth_frames'] for r in subset):,} | "
            f"{sum(r['paired_timestamps'] for r in subset):,} | "
            f"{sum(r['rgb_only_timestamps'] for r in subset):,} | "
            f"{sum(r['depth_only_timestamps'] for r in subset):,} |"
        )
    lines.extend([
        "",
        (f"Primary RGB frames per session: min {min(frame_counts)}; "
         f"median {statistics.median(frame_counts):g}; max {max(frame_counts)}."),
        "",
        "| Garment category | Sessions |",
        "|---|---:|",
    ])
    lines.extend(f"| {category} | {count} |" for category, count in sorted(by_category.items()))
    lines.extend(["", "| Named garment group | Sessions |", "|---|---:|"])
    group_counts = Counter(row["garment_key"] for row in rows)
    lines.extend(f"| {group} | {count} |" for group, count in sorted(group_counts.items()))
    lines.extend(["", "| Development source split | Garments | Sessions |",
                  "|---|---:|---:|"])
    lines.extend(f"| {split} | {garments_by_split[split]} | {by_split[split]} |"
                 for split in ("train", "val", "test"))
    if spans:
        lines.extend(["", "Primary RGB timestamp span per session (capture span, **not**",
                      ("validated episode duration): "
                       f"min {min(spans):.1f} s; median {statistics.median(spans):.1f} s; "
                       f"max {max(spans):.1f} s across {len(spans)} sessions.")])
    lines.extend([
        "", "## Quality findings and decisions", "",
        "- Exact timestamp pairing and sampled PNG reads are preliminary checks only;",
        "  frame contents, full ZIP integrity, and action/RGB-D synchronization",
        "  still need validation.",
        "- No verified ground-truth cloth-mask or frozen 12-landmark annotations were",
        "  identified in this index; mask-area and visibility plots cannot be reported",
        "  from this source as ground truth.",
        "- Procedure IDs and paired demo/rollout `Episode` records are not established;",
        "  therefore procedure balance, action-magnitude plots, and a usable model-training",
        "  release are **not yet available**. Do not use the source splits as if they were",
        "  the official development-procedure release.",
        "- Next release step: coordinate source-to-`Episode` ingest and procedure mapping",
        "  with the data-pipeline owner, validate every included record, then version a",
        "  processed manifest with complete checksums and split/leakage tests.",
        "",
    ])
    failures = [r for r in rows if r["sample_error"]]
    if failures:
        lines.extend(["### Sample read failures", ""])
        lines.extend(f"- `{r['session_id']}`: {r['sample_error']}" for r in failures)
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW, help="Local Flat'n'Fold root")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    index = build_index(args.raw)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    args.report.write_text(render_report(index))
    print(f"Indexed {len(index['sessions'])} sessions from {len(index['archives'])} ZIPs")
    print(f"Manifest: {args.manifest}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
