"""Screen Flat'n'Fold T-shirt source recordings without claiming an Episode release.

The audit reads action CSVs and ZIP directories. It does not decode every image,
convert coordinate frames, assign procedure IDs, or write processed episodes.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

if __package__:
    from .build_298_80_release import ROOT, _parts
else:
    from build_298_80_release import ROOT, _parts

SOURCE_INDEX = ROOT / "data/manifests/298-80_flatnfold_tshirt_source_v0.2.json"
QA_MANIFEST = ROOT / "data/manifests/298-80_flatnfold_tshirt_quality_v0.1.json"
QA_REPORT = ROOT / "docs/reports/298-80_flatnfold_tshirt_quality.md"
COLUMNS = ("time", "left_pos", "left_ori", "left_gripper",
           "right_pos", "right_ori", "right_gripper")


def _finite_mapping(value: str | None, keys: tuple[str, ...]) -> bool:
    try:
        parsed = ast.literal_eval(value or "")
        return isinstance(parsed, dict) and all(
            key in parsed and math.isfinite(float(parsed[key])) for key in keys
        )
    except (ValueError, TypeError, SyntaxError, OverflowError):
        return False


def _valid_gripper(value: str | None) -> bool:
    try:
        numeric = float(value)
        return math.isfinite(numeric) and 0.0 <= numeric <= 1.0
    except (ValueError, TypeError, OverflowError):
        return False


def audit_action_csv(zf: ZipFile, member: str) -> dict:
    """Parse one action table; counts are source-quality checks, not actions."""
    result = {
        "header_valid": False,
        "rows": 0,
        "bad_timestamp_rows": 0,
        "duplicate_timestamp_rows": 0,
        "decreasing_timestamp_rows": 0,
        "bad_pose_rows": 0,
        "bad_gripper_rows": 0,
        "first_time_ns": None,
        "last_time_ns": None,
    }
    with zf.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
        reader = csv.DictReader(text)
        result["header_valid"] = tuple(reader.fieldnames or ()) == COLUMNS
        if not result["header_valid"]:
            return result
        previous = None
        for row in reader:
            result["rows"] += 1
            try:
                stamp = int(row["time"])
                if stamp <= 0:
                    raise ValueError("non-positive timestamp")
                if previous is not None and stamp == previous:
                    result["duplicate_timestamp_rows"] += 1
                elif previous is not None and stamp < previous:
                    result["decreasing_timestamp_rows"] += 1
                previous = stamp
                if result["first_time_ns"] is None or stamp < result["first_time_ns"]:
                    result["first_time_ns"] = stamp
                if result["last_time_ns"] is None or stamp > result["last_time_ns"]:
                    result["last_time_ns"] = stamp
            except (TypeError, ValueError, KeyError):
                result["bad_timestamp_rows"] += 1
            if not all((
                _finite_mapping(row.get("left_pos"), ("x", "y", "z")),
                _finite_mapping(row.get("right_pos"), ("x", "y", "z")),
                _finite_mapping(row.get("left_ori"), ("x", "y", "z", "w")),
                _finite_mapping(row.get("right_ori"), ("x", "y", "z", "w")),
            )):
                result["bad_pose_rows"] += 1
            if not (_valid_gripper(row.get("left_gripper")) and
                    _valid_gripper(row.get("right_gripper"))):
                result["bad_gripper_rows"] += 1
    return result


def _source_members(zf: ZipFile, path: Path, kind: str) -> tuple[dict, dict]:
    """Get primary RGB spans and action CSV members for each session."""
    spans: dict[str, list[int]] = defaultdict(list)
    actions: dict[str, list[str]] = defaultdict(list)
    for info in zf.infolist():
        if info.is_dir():
            continue
        parsed = _parts(path, info.filename, kind)
        if parsed is None:
            continue
        session, relative = parsed
        action_name = ("tracker_total_zed_modified.csv" if kind == "human"
                       else "processed_output.csv")
        if relative[-1] == action_name:
            actions[session].append(info.filename)
        primary = (relative[0].endswith("bag_images") if kind == "human"
                   else relative[0] == "bag_top_images")
        if not (primary and len(relative) == 3 and relative[1] == "rgb" and
                relative[2].lower().endswith(".png")):
            continue
        stem = Path(relative[2]).stem
        if stem.isdecimal() and len(stem) >= 16:
            spans[session].append(int(stem))
    return ({session: (min(values), max(values)) for session, values in spans.items()},
            actions)


def audit_sources(source_index: dict, repo_root: Path = ROOT) -> dict:
    """Audit exactly the archives and sessions named in a versioned source index."""
    rows_by_archive: dict[str, list[dict]] = defaultdict(list)
    for row in source_index["sessions"]:
        rows_by_archive[row["archive"]].append(row)
    if set(rows_by_archive) != {item["path"] for item in source_index["archives"]}:
        raise ValueError("Session archive paths do not match the source archive list")

    output = []
    for archive in source_index["archives"]:
        path = repo_root / archive["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        size_matches = path.stat().st_size == archive["bytes"]
        kind = "human" if path.parent.name == "Human_Demonstration" else "robot"
        with ZipFile(path) as zf:
            spans, action_members = _source_members(zf, path, kind)
            for row in rows_by_archive[archive["path"]]:
                session = row["member_root"].split("/")[-1]
                reasons = []
                members = action_members.get(session, [])
                member = members[0] if len(members) == 1 else None
                if not members:
                    reasons.append("missing_action_csv")
                elif len(members) > 1:
                    reasons.append("multiple_action_csvs")
                if member is None:
                    action = None
                else:
                    try:
                        action = audit_action_csv(zf, member)
                    except (KeyError, BadZipFile, OSError, UnicodeError, csv.Error) as exc:
                        action = None
                        reasons.append(f"action_csv_read_error:{type(exc).__name__}")
                rgb_span = spans.get(session)
                if action is not None:
                    if not action["header_valid"]:
                        reasons.append("invalid_action_header")
                    if action["rows"] == 0:
                        reasons.append("no_action_rows")
                    for field in ("bad_timestamp_rows", "decreasing_timestamp_rows",
                                  "bad_pose_rows", "bad_gripper_rows"):
                        if action[field]:
                            reasons.append(field)
                if not size_matches:
                    reasons.append("archive_size_changed")
                if row["sample_error"] is not None:
                    reasons.append("rgb_depth_sample_error")
                if row["paired_timestamps"] == 0 or rgb_span is None:
                    reasons.append("no_paired_primary_rgb_depth")
                overlap = None
                if (action is not None and rgb_span is not None and
                        action["first_time_ns"] is not None and
                        action["last_time_ns"] is not None):
                    overlap = (action["first_time_ns"] <= rgb_span[1] and
                               action["last_time_ns"] >= rgb_span[0])
                    if not overlap:
                        reasons.append("no_action_rgb_time_overlap")
                output.append({
                    "session_id": row["session_id"],
                    "archive": archive["path"],
                    "garment_key": row["garment_key"],
                    "source_split": row["split"],
                    "action_member": member,
                    "action": action,
                    "rgb_first_ns": rgb_span[0] if rgb_span else None,
                    "rgb_last_ns": rgb_span[1] if rgb_span else None,
                    "action_rgb_time_overlap": overlap,
                    "screen_reasons": reasons,
                })
    if len(output) != len(source_index["sessions"]):
        raise ValueError("Audit did not cover every indexed session")
    return {
        "version": "0.1-source-quality",
        "status": "preliminary_source_screen_not_processed_episode_release",
        "source_index": "data/manifests/298-80_flatnfold_tshirt_source_v0.2.json",
        "source_version": source_index["version"],
        "checks": "action CSV syntax/finite values, duplicate/decreasing timestamps, RGB overlap, "
                  "archive size, and indexed RGB-D samples",
        "limitations": "No full ZIP checksum or full-frame decode; no coordinate conversion, "
                       "procedure mapping, demo/rollout pairing, or Episode records",
        "sessions": output,
    }


def render_report(audit: dict) -> str:
    rows = audit["sessions"]
    reasons = Counter(reason for row in rows for reason in row["screen_reasons"])
    action_rows = sum(row["action"]["rows"] for row in rows if row["action"] is not None)
    duplicate_rows = sum(row["action"]["duplicate_timestamp_rows"] for row in rows
                         if row["action"] is not None)
    duplicate_sessions = sum(bool(row["action"]["duplicate_timestamp_rows"])
                             for row in rows if row["action"] is not None)
    bad_pose_rows = sum(row["action"]["bad_pose_rows"] for row in rows
                        if row["action"] is not None)
    lines = [
        "# 298-80 — Flat'n'Fold T-shirt source-quality screen",
        "",
        f"Source index: `{audit['source_index']}` (`{audit['source_version']}`).",
        "**Status: preliminary source QA, not a processed Episode release.**",
        "",
        f"- Indexed recording folders audited: {len(rows)}.",
        f"- Action CSV rows parsed: {action_rows:,}.",
        f"- Sessions with no flagged findings: {sum(not row['screen_reasons'] for row in rows)}.",
        (f"- Sessions with at least one screen finding: "
         f"{sum(bool(row['screen_reasons']) for row in rows)}."),
        f"- Rows with missing or invalid pose values: {bad_pose_rows:,}.",
        (f"- Repeated action timestamps (reported, not treated as failures): "
         f"{duplicate_rows:,} rows across {duplicate_sessions} sessions."),
        "",
        "| Finding | Sessions |",
        "|---|---:|",
    ]
    lines.extend(f"| {reason} | {count} |" for reason, count in sorted(reasons.items()))
    if not reasons:
        lines.append("| None in this limited screen | 0 |")
    lines.extend([
        "", "## Scope and limits", "",
        "- CSV values are screened for parseability, finite poses, gripper range and time order.",
        "  Primary RGB timestamps are compared with action timestamp spans.",
        "  Duplicate timestamps are reported separately from decreasing timestamps.",
        "- The source index sampled one RGB and depth PNG per session; this audit does not",
        "  decode every frame or compute full-archive SHA-256 checksums.",
        "- A screen pass does not validate physical action semantics, camera calibration,",
        "  cloth masks, 12-landmark ground truth, or human/robot coordinate transforms.",
        "- ZUPA procedure IDs and reviewed demo/rollout pairings are unavailable. The source",
        "  split must not be called a processed train/validation/test Episode release.",
        "",
    ])
    if reasons:
        lines.extend(["## Affected sessions", ""])
        lines.extend(
            f"- `{row['session_id']}`: {', '.join(row['screen_reasons'])}"
            for row in rows if row["screen_reasons"]
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, default=SOURCE_INDEX)
    parser.add_argument("--manifest", type=Path, default=QA_MANIFEST)
    parser.add_argument("--report", type=Path, default=QA_REPORT)
    args = parser.parse_args()
    audit = audit_sources(json.loads(args.source_index.read_text()))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    args.report.write_text(render_report(audit))
    print(f"Screened {len(audit['sessions'])} source sessions")
    print(f"Manifest: {args.manifest}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
