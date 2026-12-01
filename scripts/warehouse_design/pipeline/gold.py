"""Gold release from the ledger: the same layout as build_prod_from_raw.py's prod-v1.

    releases/<release_id>/catalog/{source_version,raw_asset,ingest_event,episode,release_member}.parquet
    releases/<release_id>/{train,val}/{policy_pairs,visual_programs,skill_steps,dynamics}/part-000.parquet
    releases/<release_id>/reference/ditto_reference.parquet
    releases/<release_id>/bundles/<source>/<episode_id>.npz
    releases/<release_id>/manifest.json, READY.json (written last)
    evaluation/test_sealed/<release_id>/<source>/<episode_id>/{payload.npz,meta.json}

Rows match warehouse_design/schemas.py exactly (a missing column is an error, not a
null). Sealed-test episodes appear nowhere under releases/, not even as counts.
The release is built in a temporary folder; an identical existing release is left as
it is, and a different one is only replaced when asked.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from warehouse_design.pipeline.common import (
    ACTION_DIM,
    EE_SPACES,
    TRANSFORM_VERSION,
    episode_id,
    sha256_bytes,
    sha256_file,
    short_hash,
)
from warehouse_design.pipeline.garments import SPLIT_SEED, TEST_FRAC, VAL_FRAC, check_no_straddle
from warehouse_design.pipeline.ledger import write_table
from warehouse_design.schemas import (
    DITTO_REFERENCE_SCHEMA,
    DYNAMICS_SCHEMA,
    EPISODE_SCHEMA,
    INGEST_EVENT_SCHEMA,
    POLICY_PAIRS_SCHEMA,
    RAW_ASSET_SCHEMA,
    RELEASE_MEMBER_SCHEMA,
    SKILL_STEPS_SCHEMA,
    SOURCE_VERSION_SCHEMA,
    VISUAL_PROGRAMS_SCHEMA,
)

SOURCE_INFO = {
    "flatnfold": ("onedrive-human+robot", "CC-BY-4.0", "onedrive://zupa-data-share"),
    "vrfolding": ("hf-ZohebW/vr-folding-data", "unverified (see upstream)",
                  "https://huggingface.co/datasets/ZohebW/vr-folding-data"),
    "agilex": ("hf-villekuosmanen/agilex_tian_fold_cloth", "unverified (see upstream)",
               "https://huggingface.co/datasets/villekuosmanen/agilex_tian_fold_cloth"),
    "sim": ("repo-envs-grid", "project-internal", "local://scripts/envs"),
}


class ReleaseExists(RuntimeError):
    pass


def scene_group(row: dict) -> str:
    """The capture setup an episode was recorded in: rig for real data, backend and level for sim.

    e.g. ``flatnfold|human``, ``flatnfold|robot``, ``vrfolding|vr``, ``agilex|robot``, ``sim|grid|L2``.
    """
    if row["source"] == "sim":
        parts = row["record_id"].split("/")            # sim/<procedure>/<level>/s#####
        level = parts[2] if len(parts) > 3 else "unknown"
        return f"sim|{row['backend']}|{level}"
    return f"{row['source']}|{row['sub_source']}"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_release(root: Path, release_id: str, accepted: list[dict], splits: dict[str, str],
                  keyframes: int, replace: bool = False) -> tuple[Path, str, dict]:
    """Returns (release dir, "created" | "unchanged" | "replaced", counts per source/split)."""
    root = Path(root)
    rel_dir = root / "releases" / release_id
    sealed_dir = root / "evaluation" / "test_sealed" / release_id
    tmp_rel = root / "releases" / f".{release_id}.tmp"
    tmp_sealed = root / "evaluation" / "test_sealed" / f".{release_id}.tmp"
    for d in (tmp_rel, tmp_sealed):
        shutil.rmtree(d, ignore_errors=True)
    tmp_rel.mkdir(parents=True)
    tmp_sealed.mkdir(parents=True)

    rows = sorted(accepted, key=lambda r: r["record_id"])
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    tables: dict[str, list[dict]] = defaultdict(list)
    first_seen: dict[str, str] = {}
    members_all = []

    for r in rows:
        src, split, eid = r["source"], splits[r["garment_group"]], episode_id(r["record_id"])
        members_all.append({"garment_group": r["garment_group"], "split": split})
        counts[src][split] += 1
        payload = root / r["payload_key"]
        if split == "test_sealed":
            d = tmp_sealed / src / eid
            _link(payload, d / "payload.npz")
            (d / "meta.json").write_text(json.dumps({
                "episode_id": eid, "record_id": r["record_id"], "source_name": src,
                "sub_source": r["sub_source"], "procedure_id": r["procedure_id"],
                "garment_group": r["garment_group"], "action_space": r["action_space"],
                "n_actions": r["n_actions"], "fps": r["fps"], "has_rgb": r["has_rgb"],
                "has_depth": r["has_depth"], "payload_sha256": r["payload_sha256"],
            }, indent=2, sort_keys=True))
            continue

        first_seen[src] = min(first_seen.get(src, r["staged_at"]), r["staged_at"])
        bundle_key = f"releases/{release_id}/bundles/{src}/{eid}.npz"
        _link(payload, tmp_rel / "bundles" / src / f"{eid}.npz")
        raw_id = f"raw_{short_hash(r['record_id'])}"
        ee = r["action_space"] in EE_SPACES
        tables["raw_asset"].append({
            "raw_id": raw_id, "source_id": f"src_{src}", "take_id": r["record_id"],
            "member_path": r["raw_uri"], "bytes": r["raw_bytes"], "raw_sha256": r["raw_sha256"],
            "is_sealed": False,
        })
        tables["ingest_event"].append({
            "event_id": f"evt_{short_hash(r['record_id'] + r['idempotency_key'])}",
            "idempotency_key": r["idempotency_key"], "job_id": r["run_id"], "batch_id": r["batch_id"],
            "raw_id": raw_id, "transform_version": r["transform_version"], "status": "accepted",
            "reason": "", "bytes_processed": r["raw_bytes"], "timestamp_utc": r["staged_at"],
        })
        tables["episode"].append({
            "episode_id": eid, "source_name": src, "raw_id": raw_id, "procedure_id": r["procedure_id"],
            "garment_group": r["garment_group"], "subject_group": r["sub_source"], "scene_group": scene_group(r),
            "backend": r["backend"], "action_space": r["action_space"], "n_frames": r["n_states"],
            "n_actions": r["n_actions"], "fps": r["fps"], "has_rgb": r["has_rgb"],
            "has_depth": r["has_depth"], "has_calibration": False, "qc_passed": True,
            "bundle_key": bundle_key, "bundle_sha256": r["payload_sha256"],
        })
        tables["release_member"].append({
            "release_id": release_id, "episode_id": eid, "procedure_id": r["procedure_id"],
            "study_role": "dev", "split": split, "garment_group": r["garment_group"],
            "bundle_key": bundle_key, "bundle_sha256": r["payload_sha256"],
        })
        if ee:
            tables[f"{split}/policy_pairs"].append({
                "release_id": release_id, "pair_id": f"pair_{eid}", "split": split,
                "procedure_id": r["procedure_id"], "demo_episode_id": eid, "demo_bundle_key": bundle_key,
                "exec_episode_id": eid, "exec_bundle_key": bundle_key, "n_exec_actions": r["n_actions"],
                "chunk_size": 16, "action_dim": ACTION_DIM, "reviewed_by": "auto-qc",
            })
            tables[f"{split}/dynamics"].append({
                "release_id": release_id, "sequence_id": f"seq_{eid}", "split": split, "episode_id": eid,
                "bundle_key": bundle_key, "backend": r["backend"], "n_transitions": r["n_actions"],
                "n_landmarks": 0, "action_dim": ACTION_DIM, "outcome_tag": r["outcome_tag"],
            })

    check_no_straddle(members_all)
    unknown = ("unknown", "unknown", "unknown")
    tables["source_version"] = [
        {"source_id": f"src_{s}", "source_name": s, "revision": SOURCE_INFO.get(s, unknown)[0],
         "license": SOURCE_INFO.get(s, unknown)[1], "upstream_uri": SOURCE_INFO.get(s, unknown)[2],
         "acquired_at": first_seen[s]}
        for s in sorted(first_seen)
    ]

    specs = [
        ("source_version", SOURCE_VERSION_SCHEMA, "catalog/source_version.parquet"),
        ("raw_asset", RAW_ASSET_SCHEMA, "catalog/raw_asset.parquet"),
        ("ingest_event", INGEST_EVENT_SCHEMA, "catalog/ingest_event.parquet"),
        ("episode", EPISODE_SCHEMA, "catalog/episode.parquet"),
        ("release_member", RELEASE_MEMBER_SCHEMA, "catalog/release_member.parquet"),
        ("reference/ditto_reference", DITTO_REFERENCE_SCHEMA, "reference/ditto_reference.parquet"),
    ]
    for split in ("train", "val"):
        specs += [
            (f"{split}/policy_pairs", POLICY_PAIRS_SCHEMA, f"{split}/policy_pairs/part-000.parquet"),
            (f"{split}/visual_programs", VISUAL_PROGRAMS_SCHEMA, f"{split}/visual_programs/part-000.parquet"),
            (f"{split}/skill_steps", SKILL_STEPS_SCHEMA, f"{split}/skill_steps/part-000.parquet"),
            (f"{split}/dynamics", DYNAMICS_SCHEMA, f"{split}/dynamics/part-000.parquet"),
        ]
    artifacts = {}
    for name, schema, rel in specs:
        path = tmp_rel / rel
        write_table(tables.get(name, []), schema, path)
        artifacts[name] = {"relative_path": f"releases/{release_id}/{rel}", "sha256": sha256_file(path),
                           "rows": len(tables.get(name, []))}

    dev_counts = {s: {k: v for k, v in c.items() if k != "test_sealed"} for s, c in sorted(counts.items())}
    manifest = {
        "release_id": release_id, "builder": "warehouse_design.pipeline",
        "transform_version": TRANSFORM_VERSION, "rgb_keyframes_per_episode": keyframes, "rgb_hw": 224,
        "split_policy": {"group_key": "garment_group", "train_frac": 1 - VAL_FRAC - TEST_FRAC,
                         "val_frac": VAL_FRAC, "test_frac": TEST_FRAC, "seed": SPLIT_SEED,
                         "assignment": "frozen per garment_group in ledger/split_assignment",
                         "test_disclosed_in_prod": False},
        "source_counts": dev_counts, "artifacts": artifacts,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    (tmp_rel / "manifest.json").write_bytes(manifest_bytes)
    sealed_manifest = {"release_id": release_id, "episodes": sum(c.get("test_sealed", 0) for c in counts.values()),
                       "per_source": {s: c.get("test_sealed", 0) for s, c in sorted(counts.items())}}
    (tmp_sealed / "manifest.json").write_text(json.dumps(sealed_manifest, indent=2, sort_keys=True))

    status = "created"
    if rel_dir.exists():
        same = ((rel_dir / "manifest.json").is_file() and (rel_dir / "READY.json").is_file()
                and (rel_dir / "manifest.json").read_bytes() == manifest_bytes)
        if same:
            shutil.rmtree(tmp_rel)
            shutil.rmtree(tmp_sealed)
            return rel_dir, "unchanged", {k: dict(v) for k, v in counts.items()}
        if not replace:
            shutil.rmtree(tmp_rel)
            shutil.rmtree(tmp_sealed)
            raise ReleaseExists(
                f"Release {release_id!r} exists with different content. Use a new --release id, "
                f"or pass --replace-release to rebuild it.")
        _swap(rel_dir, tmp_rel)
        status = "replaced"
    else:
        tmp_rel.rename(rel_dir)
    if sealed_dir.exists():
        _swap(sealed_dir, tmp_sealed)
    else:
        tmp_sealed.rename(sealed_dir)

    (rel_dir / "READY.json").write_text(json.dumps({
        "release_id": release_id, "ready": True, "manifest_sha256": sha256_bytes(manifest_bytes),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    return rel_dir, status, {k: dict(v) for k, v in counts.items()}


def _swap(live: Path, new: Path) -> None:
    old = live.with_name(f".{live.name}.old")
    shutil.rmtree(old, ignore_errors=True)
    live.rename(old)
    new.rename(live)
    shutil.rmtree(old, ignore_errors=True)
