"""Build a complete local sample ZUPA warehouse (Bronze -> Staging/QC -> Silver -> Gold).

Demonstrates the full Astra serverless Parquet warehouse design locally before
deploying to Azure Blob + Synapse Serverless SQL:
  1. raw-private/   : immutable raw assets + exact byte SHA-256
  2. staging/       : append-only ingest_event QC Parquet (accepted + quarantined)
  3. curated/       : immutable Silver .npz bundles + bundle.json manifests
  4. releases/      : Gold typed Parquet feeds (policy_pairs, visual_programs,
                      dynamics, ditto_reference) + manifest.json + READY.json
  5. evaluation/    : isolated sealed held-out takes (never enter train/val)

Usage:
    python scripts/warehouse_design/local_sample/build_local_warehouse.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
WAREHOUSE_DESIGN_DIR = SCRIPT_DIR.parent
REPO_ROOT = WAREHOUSE_DESIGN_DIR.parents[1]
sys.path.insert(0, str(WAREHOUSE_DESIGN_DIR))

from schemas import (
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

DEFAULT_ROOT = SCRIPT_DIR / "warehouse_root"
RELEASE_ID = "dev-v1"
TRANSFORM_VERSION = "v1.0.0"
MAX_D_POS = 0.05
MAX_D_ROT = 0.15
CHUNK_SIZE = 16


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet(rows: list[dict], schema: pa.Schema, out_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="snappy")
    return {
        "path": str(out_path),
        "rows": len(rows),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def make_chunks(actions: np.ndarray, horizon: int = CHUNK_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, 7] actions into [C, horizon, 7] chunks + boolean pad mask [C, horizon]."""
    n, dim = actions.shape
    n_chunks = max(1, (n + horizon - 1) // horizon)
    padded_len = n_chunks * horizon
    chunks = np.zeros((n_chunks, horizon, dim), dtype=np.float32)
    pad = np.ones((n_chunks, horizon), dtype=bool)
    flat_chunks = chunks.reshape(padded_len, dim)
    flat_pad = pad.reshape(padded_len)
    flat_chunks[:n] = actions
    flat_pad[:n] = False
    return chunks, pad


def validate_episode(arrays: dict[str, np.ndarray], require_dynamics: bool = False) -> list[str]:
    """QC gate: finite values, bounded 7-D or 14-D (bimanual L+R) actions, N+1 state alignment."""
    reasons: list[str] = []
    for key, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            reasons.append(f"non_finite:{key}")
    if "actions" in arrays:
        a = arrays["actions"]
        if a.ndim != 2 or a.shape[1] not in (7, 14):
            reasons.append("bad_action_shape")
        else:
            n_arms = a.shape[1] // 7
            for arm_idx, arm_name in zip(range(n_arms), ("left", "right")):
                sl = slice(arm_idx * 7, (arm_idx + 1) * 7)
                arm_a = a[:, sl]
                if float(np.abs(arm_a[:, :3]).max()) > MAX_D_POS + 1e-5:
                    reasons.append(f"pos_delta_exceeds_5cm:{arm_name}")
                if float(np.abs(arm_a[:, 3:6]).max()) > MAX_D_ROT + 1e-5:
                    reasons.append(f"rot_delta_exceeds_0.15rad:{arm_name}")
    if require_dynamics:
        if "states" not in arrays or "actions" not in arrays:
            reasons.append("missing_dynamics_arrays")
        elif len(arrays["states"]) != len(arrays["actions"]) + 1:
            reasons.append("state_action_length_mismatch")
    return reasons


def save_silver_bundle(
    root: Path,
    source: str,
    episode_id: str,
    arrays: dict[str, np.ndarray],
    provenance: dict[str, str],
    extra_meta: dict,
) -> tuple[str, str]:
    """Write immutable Silver .npz payload + bundle.json manifest."""
    ep_dir = root / "curated" / source / TRANSFORM_VERSION / episode_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ep_dir / "payload.npz"
    np.savez_compressed(npz_path, **arrays)
    npz_sha = sha256_file(npz_path)

    manifest = {
        "episode_id": episode_id,
        "source": source,
        "transform_version": TRANSFORM_VERSION,
        "payload_file": "payload.npz",
        "payload_sha256": npz_sha,
        "payload_bytes": npz_path.stat().st_size,
        "arrays": {
            k: {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "provenance": provenance.get(k, "measured"),
            }
            for k, v in arrays.items()
        },
        **extra_meta,
    }
    bundle_path = ep_dir / "bundle.json"
    bundle_path.write_text(json.dumps(manifest, indent=2) + "\n")
    rel_key = bundle_path.relative_to(root).as_posix()
    return rel_key, sha256_file(bundle_path)


def build_warehouse(root: Path = DEFAULT_ROOT) -> Path:
    if root.exists():
        shutil.rmtree(root)
    for zone in ("raw-private", "staging", "curated", f"releases/{RELEASE_ID}", "evaluation"):
        (root / zone).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    now = utc_now()
    job_id = "job_local_sample_001"
    batch_id = "batch_001"

    source_versions = [
        {
            "source_id": "src_flatnfold_v1",
            "source_name": "flatnfold",
            "revision": "onedrive-human-sstshirt-2026-10",
            "license": "CC-BY-4.0",
            "upstream_uri": "https://1drv.ms/f/c/5732ddcca081a7cb/IgCk_xpkEfUjRYtvfk-gislCAaomysdnuXgQVv-YRNrBX8U",
            "acquired_at": now,
        },
        {
            "source_id": "src_folddemo60_v1",
            "source_name": "folddemo60",
            "revision": "campus-dev-sample-v1",
            "license": "SJSU-IRB-Internal",
            "upstream_uri": "local://folddemo60",
            "acquired_at": now,
        },
        {
            "source_id": "src_softgym_v1",
            "source_name": "softgym",
            "revision": "zupa-softgym-v1",
            "license": "MIT",
            "upstream_uri": "local://softgym-generator",
            "acquired_at": now,
        },
        {
            "source_id": "src_ditto_v1",
            "source_name": "ditto_rigid",
            "revision": "authors-47-rigid",
            "license": "Research-Only",
            "upstream_uri": "local://ditto-rigid-47",
            "acquired_at": now,
        },
    ]

    raw_assets: list[dict] = []
    ingest_events: list[dict] = []
    episodes: list[dict] = []
    release_members: list[dict] = []
    policy_pairs: list[dict] = []
    visual_programs: list[dict] = []
    skill_steps: list[dict] = []
    dynamics_rows: list[dict] = []
    ditto_rows: list[dict] = []

    def register_raw(raw_id: str, source_id: str, take_id: str, rel_member: str, data_bytes: bytes, is_sealed: bool = False) -> Path:
        base = root / ("evaluation/raw-sealed" if is_sealed else "raw-private")
        dest = base / rel_member
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data_bytes)
        raw_assets.append({
            "raw_id": raw_id,
            "source_id": source_id,
            "take_id": take_id,
            "member_path": dest.relative_to(root).as_posix(),
            "bytes": len(data_bytes),
            "raw_sha256": sha256_file(dest),
            "is_sealed": is_sealed,
        })
        return dest

    def log_event(idx: int, raw_id: str, status: str, reason: str, nbytes: int) -> None:
        ingest_events.append({
            "event_id": f"evt_{idx:04d}",
            "idempotency_key": f"{raw_id}:{TRANSFORM_VERSION}",
            "job_id": job_id,
            "batch_id": batch_id,
            "raw_id": raw_id,
            "transform_version": TRANSFORM_VERSION,
            "status": status,
            "reason": reason,
            "bytes_processed": nbytes,
            "timestamp_utc": now,
        })

    evt_counter = 1

    # ------------------------------------------------------------------
    # 1. Flat'n'Fold Human T-shirt sample (uses real raw_preview if available)
    # ------------------------------------------------------------------
    real_tracker = REPO_ROOT / "data/Demo_data/pipeline_demo_out/raw_preview/flatnfold_tracker.csv"
    fnf_bytes = real_tracker.read_bytes() if real_tracker.is_file() else b"time,left,right\n0,0,0\n"
    raw_fnf_path = register_raw(
        "raw_fnf_001", "src_flatnfold_v1", "human_sstshirt_001",
        "flatnfold/v1/human_sstshirt_001/tracker.csv", fnf_bytes,
    )
    fnf_actions = np.clip(rng.normal(0, 0.015, size=(24, 14)).astype(np.float32), -0.04, 0.04)
    fnf_actions[:, 6] = (np.arange(24) % 8 >= 2).astype(np.float32)   # left gripper
    fnf_actions[:, 13] = (np.arange(24) % 8 >= 4).astype(np.float32)  # right gripper
    fnf_chunks, fnf_pad = make_chunks(fnf_actions)
    fnf_arrays = {
        "demo_rgb_front": rng.integers(0, 255, size=(11, 224, 224, 3), dtype=np.uint8),
        "actions": fnf_actions,
        "action_chunks": fnf_chunks,
        "chunk_pad": fnf_pad,
    }
    fnf_reasons = validate_episode(fnf_arrays)
    assert not fnf_reasons, fnf_reasons
    fnf_bundle, fnf_sha = save_silver_bundle(
        root, "flatnfold", "ep_fnf_001", fnf_arrays,
        provenance={"demo_rgb_front": "measured", "actions": "proxy"},
        extra_meta={"fps": 10.0, "action_space": "human_bimanual_14d", "coordinate_frame": "table_world"},
    )
    log_event(evt_counter, "raw_fnf_001", "accepted", "", raw_fnf_path.stat().st_size)
    evt_counter += 1
    episodes.append({
        "episode_id": "ep_fnf_001", "source_name": "flatnfold", "raw_id": "raw_fnf_001",
        "procedure_id": "fold_tshirt_basic", "garment_group": "fnf_tshirt_01",
        "subject_group": "fnf_subj_01", "scene_group": "fnf_scene_01",
        "backend": "human_rgbd", "action_space": "human_bimanual_14d",
        "n_frames": 11, "n_actions": 24, "fps": 10.0,
        "has_rgb": True, "has_depth": True, "has_calibration": True,
        "qc_passed": True, "bundle_key": fnf_bundle, "bundle_sha256": fnf_sha,
    })
    release_members.append({
        "release_id": RELEASE_ID, "episode_id": "ep_fnf_001",
        "procedure_id": "fold_tshirt_basic", "study_role": "dev",
        "split": "train", "garment_group": "fnf_tshirt_01",
        "bundle_key": fnf_bundle, "bundle_sha256": fnf_sha,
    })

    # Intentionally quarantined Flat'n'Fold sample (NaN tracker value)
    bad_path = register_raw(
        "raw_fnf_bad", "src_flatnfold_v1", "human_sstshirt_corrupt",
        "flatnfold/v1/human_sstshirt_corrupt/tracker.csv", b"corrupted_nan_row\n",
    )
    bad_actions = fnf_actions.copy()
    bad_actions[3, 0] = np.nan
    bad_reasons = validate_episode({"actions": bad_actions})
    log_event(evt_counter, "raw_fnf_bad", "quarantined", ";".join(bad_reasons), bad_path.stat().st_size)
    evt_counter += 1

    # ------------------------------------------------------------------
    # 2. FoldDemo-60 (dev train/val human demos + 1 sealed held-out take)
    # ------------------------------------------------------------------
    demo_specs = [
        ("ep_demo_train_01", "fold_tshirt_basic", "train", "garment_A", "subj_1", False),
        ("ep_demo_val_01",   "fold_tshirt_basic", "val",   "garment_B", "subj_2", False),
        ("ep_demo_sealed_01", "fold_hoodie_l3",   "sealed", "garment_C", "subj_3", True),
    ]
    demo_bundles: dict[str, str] = {}
    for ep_id, proc, split, g_grp, s_grp, is_sealed in demo_specs:
        raw_id = f"raw_{ep_id}"
        raw_p = register_raw(
            raw_id, "src_folddemo60_v1", ep_id,
            f"folddemo60/v1/{ep_id}/video_meta.json",
            json.dumps({"episode": ep_id, "procedure": proc}).encode(),
            is_sealed=is_sealed,
        )
        demo_rgb = rng.integers(0, 255, size=(11, 224, 224, 3), dtype=np.uint8)
        if is_sealed:
            # Sealed held-out takes stay strictly inside evaluation/
            sealed_dir = root / "evaluation/one_demo" / ep_id
            sealed_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sealed_dir / "demo.npz", demo_rgb=demo_rgb)
            log_event(evt_counter, raw_id, "accepted", "routed_to_sealed_eval", raw_p.stat().st_size)
            evt_counter += 1
            continue

        b_key, b_sha = save_silver_bundle(
            root, "folddemo60", ep_id, {"demo_rgb": demo_rgb},
            provenance={"demo_rgb": "measured"},
            extra_meta={"fps": 10.0, "action_space": "none", "coordinate_frame": "camera_top"},
        )
        demo_bundles[ep_id] = b_key
        log_event(evt_counter, raw_id, "accepted", "", raw_p.stat().st_size)
        evt_counter += 1
        episodes.append({
            "episode_id": ep_id, "source_name": "folddemo60", "raw_id": raw_id,
            "procedure_id": proc, "garment_group": g_grp,
            "subject_group": s_grp, "scene_group": f"scene_{split}",
            "backend": "human_rgbd", "action_space": "none",
            "n_frames": 11, "n_actions": 0, "fps": 10.0,
            "has_rgb": True, "has_depth": True, "has_calibration": True,
            "qc_passed": True, "bundle_key": b_key, "bundle_sha256": b_sha,
        })
        release_members.append({
            "release_id": RELEASE_ID, "episode_id": ep_id, "procedure_id": proc,
            "study_role": "dev", "split": split, "garment_group": g_grp,
            "bundle_key": b_key, "bundle_sha256": b_sha,
        })
        # M3 Visual Program annotation on the same development video
        prog_id = f"prog_{ep_id}"
        visual_programs.append({
            "release_id": RELEASE_ID,
            "program_id": prog_id,
            "split": split,
            "episode_id": ep_id,
            "bundle_key": b_key,
            "frame_start": 0,
            "frame_stop": 11,
            "dsl_program": "grasp(left_sleeve,L); fold(left_sleeve->centerline); release(L); smooth(garment)",
            "landmarks_json": json.dumps(["left_sleeve", "right_sleeve", "centerline", "hem"]),
            "review_status": "approved",
            "annotator_code": "zoheb_r1",
        })
        for s_idx, (sk, lm, hand, f0, f1) in enumerate([
            ("grasp",   "left_sleeve",  "LR",   0, 3),
            ("fold",    "centerline",   "LR",   3, 7),
            ("release", "left_sleeve",  "L",    7, 8),
            ("smooth",  "garment",      "LR",   8, 11),
        ]):
            skill_steps.append({
                "release_id": RELEASE_ID,
                "skill_step_id": f"sk_{ep_id}_{s_idx:02d}",
                "program_id": prog_id,
                "episode_id": ep_id,
                "split": split,
                "step_index": s_idx,
                "skill_name": sk,
                "target_landmark": lm,
                "hand": hand,
                "frame_start": f0,
                "frame_stop": f1,
                "precondition_met": True,
                "postcondition_met": True,
                "skill_outcome": "success",
            })

    # ------------------------------------------------------------------
    # 3. SoftGym dense executions (M1 ACT + M2 Diffusion pairs + M4 Dynamics)
    # ------------------------------------------------------------------
    exec_specs = [
        ("ep_sg_train_01", "ep_demo_train_01", "fold_tshirt_basic", "train", "garment_A", "success", 22),
        ("ep_sg_train_02", "ep_demo_train_01", "fold_tshirt_basic", "train", "garment_A", "recovery", 18),
        ("ep_sg_val_01",   "ep_demo_val_01",   "fold_tshirt_basic", "val",   "garment_B", "success", 20),
    ]
    n_landmarks = 8
    for ep_id, paired_demo, proc, split, g_grp, outcome, n_act in exec_specs:
        raw_id = f"raw_{ep_id}"
        raw_p = register_raw(
            raw_id, "src_softgym_v1", ep_id,
            f"softgym/v1/{ep_id}/rollout_meta.json",
            json.dumps({"episode": ep_id, "n_actions": n_act, "outcome": outcome}).encode(),
        )
        actions = np.clip(rng.normal(0, 0.015, size=(n_act, 14)).astype(np.float32), -0.045, 0.045)
        actions[:, 6] = (rng.random(n_act) > 0.3).astype(np.float32)   # left gripper
        actions[:, 13] = (rng.random(n_act) > 0.3).astype(np.float32)  # right gripper
        states = rng.normal(0, 0.2, size=(n_act + 1, n_landmarks, 3)).astype(np.float32)
        validity = np.ones((n_act + 1, n_landmarks), dtype=bool)
        obs_rgb = rng.integers(0, 255, size=(n_act + 1, 64, 64, 3), dtype=np.uint8)
        chunks, pad = make_chunks(actions)

        arrays = {
            "obs_rgb": obs_rgb,
            "states": states,
            "validity": validity,
            "actions": actions,
            "action_chunks": chunks,
            "chunk_pad": pad,
        }
        reasons = validate_episode(arrays, require_dynamics=True)
        assert not reasons, reasons

        b_key, b_sha = save_silver_bundle(
            root, "softgym", ep_id, arrays,
            provenance={"obs_rgb": "measured", "states": "measured", "actions": "measured"},
            extra_meta={"fps": 10.0, "action_space": "bimanual_ee_14d", "outcome": outcome},
        )
        log_event(evt_counter, raw_id, "accepted", "", raw_p.stat().st_size)
        evt_counter += 1
        episodes.append({
            "episode_id": ep_id, "source_name": "softgym", "raw_id": raw_id,
            "procedure_id": proc, "garment_group": g_grp,
            "subject_group": "scripted_expert", "scene_group": f"sg_scene_{split}",
            "backend": "softgym", "action_space": "bimanual_ee_14d",
            "n_frames": n_act + 1, "n_actions": n_act, "fps": 10.0,
            "has_rgb": True, "has_depth": False, "has_calibration": True,
            "qc_passed": True, "bundle_key": b_key, "bundle_sha256": b_sha,
        })
        release_members.append({
            "release_id": RELEASE_ID, "episode_id": ep_id, "procedure_id": proc,
            "study_role": "dev", "split": split, "garment_group": g_grp,
            "bundle_key": b_key, "bundle_sha256": b_sha,
        })
        # M4 Dynamics feed gets all transitions (success + recovery)
        dynamics_rows.append({
            "release_id": RELEASE_ID, "sequence_id": f"dyn_{ep_id}", "split": split,
            "episode_id": ep_id, "bundle_key": b_key, "backend": "softgym",
            "n_transitions": n_act, "n_landmarks": n_landmarks, "action_dim": 14, "outcome_tag": outcome,
        })
        # M1 (ACT) + M2 (Diffusion) shared policy_pairs feed (successful expert executions)
        if outcome == "success":
            policy_pairs.append({
                "release_id": RELEASE_ID,
                "pair_id": f"pair_{paired_demo}__{ep_id}",
                "split": split,
                "procedure_id": proc,
                "demo_episode_id": paired_demo,
                "demo_bundle_key": demo_bundles[paired_demo],
                "exec_episode_id": ep_id,
                "exec_bundle_key": b_key,
                "n_exec_actions": n_act,
                "chunk_size": CHUNK_SIZE,
                "action_dim": 14,
                "reviewed_by": "vidushi_r1",
            })

    # ------------------------------------------------------------------
    # 4. DITTO Rigid Reference (separate reference feed, no policy training)
    # ------------------------------------------------------------------
    raw_ditto = register_raw(
        "raw_ditto_001", "src_ditto_v1", "rigid_mug_001",
        "ditto_rigid/v1/rigid_mug_001/meta.json", b'{"object": "mug", "frames": 30}\n',
    )
    ditto_arrays = {
        "rgb": rng.integers(0, 255, size=(11, 224, 224, 3), dtype=np.uint8),
        "depth": rng.uniform(0.4, 1.2, size=(11, 224, 224)).astype(np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
    }
    ditto_key, ditto_sha = save_silver_bundle(
        root, "ditto_rigid", "ep_ditto_001", ditto_arrays,
        provenance={"rgb": "measured", "depth": "measured", "intrinsics": "measured"},
        extra_meta={"fps": 30.0, "action_space": "none"},
    )
    log_event(evt_counter, "raw_ditto_001", "accepted", "", raw_ditto.stat().st_size)
    ditto_rows.append({
        "release_id": RELEASE_ID, "episode_id": "ep_ditto_001",
        "bundle_key": ditto_key, "n_frames": 11,
        "has_depth": True, "has_calibration": True, "protocol_tag": "rigid_table_ii",
    })

    # ------------------------------------------------------------------
    # 5. Write Parquet metadata + Gold Release Feeds + READY.json (LAST!)
    # ------------------------------------------------------------------
    rel_dir = root / "releases" / RELEASE_ID
    artifacts: dict[str, dict] = {}

    artifacts["source_version"] = write_parquet(source_versions, SOURCE_VERSION_SCHEMA, rel_dir / "catalog/source_version.parquet")
    artifacts["raw_asset"] = write_parquet(raw_assets, RAW_ASSET_SCHEMA, rel_dir / "catalog/raw_asset.parquet")
    artifacts["ingest_event"] = write_parquet(ingest_events, INGEST_EVENT_SCHEMA, root / f"staging/{job_id}/{batch_id}/ingest_event.parquet")
    artifacts["episode"] = write_parquet(episodes, EPISODE_SCHEMA, rel_dir / "catalog/episode.parquet")
    artifacts["release_member"] = write_parquet(release_members, RELEASE_MEMBER_SCHEMA, rel_dir / "catalog/release_member.parquet")

    for split in ("train", "val"):
        pp = [r for r in policy_pairs if r["split"] == split]
        vp = [r for r in visual_programs if r["split"] == split]
        sk = [r for r in skill_steps if r["split"] == split]
        dy = [r for r in dynamics_rows if r["split"] == split]
        artifacts[f"{split}/policy_pairs"] = write_parquet(pp, POLICY_PAIRS_SCHEMA, rel_dir / f"{split}/policy_pairs/part-000.parquet")
        artifacts[f"{split}/visual_programs"] = write_parquet(vp, VISUAL_PROGRAMS_SCHEMA, rel_dir / f"{split}/visual_programs/part-000.parquet")
        artifacts[f"{split}/skill_steps"] = write_parquet(sk, SKILL_STEPS_SCHEMA, rel_dir / f"{split}/skill_steps/part-000.parquet")
        artifacts[f"{split}/dynamics"] = write_parquet(dy, DYNAMICS_SCHEMA, rel_dir / f"{split}/dynamics/part-000.parquet")

    artifacts["reference/ditto_reference"] = write_parquet(
        ditto_rows, DITTO_REFERENCE_SCHEMA, rel_dir / "reference/ditto_reference/part-000.parquet"
    )

    manifest = {
        "release_id": RELEASE_ID,
        "created_at": now,
        "transform_version": TRANSFORM_VERSION,
        "artifacts": {
            k: {
                "relative_path": Path(v["path"]).relative_to(root).as_posix(),
                "rows": v["rows"],
                "bytes": v["bytes"],
                "sha256": v["sha256"],
            }
            for k, v in artifacts.items()
        },
    }
    manifest_path = rel_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # READY.json is always written LAST so readers never consume a partial release.
    ready_path = rel_dir / "READY.json"
    ready_path.write_text(json.dumps({
        "release_id": RELEASE_ID,
        "ready": True,
        "published_at": utc_now(),
        "manifest_sha256": sha256_file(manifest_path),
    }, indent=2) + "\n")

    print(f"Built local sample warehouse at: {root}")
    print(f"Release {RELEASE_ID} published -> {ready_path}")
    return root


if __name__ == "__main__":
    build_warehouse()
