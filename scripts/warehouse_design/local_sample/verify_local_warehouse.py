"""Verify the local sample ZUPA warehouse end-to-end.

Checks:
  1. READY.json + manifest.json + SHA-256 of every Parquet artifact
  2. Staging QC counts (accepted vs quarantined)
  3. Zero garment-group overlap across train/val, zero sealed procedures in train/val
  4. Real tensor load checks for all 4 Gold feeds:
     - policy_pairs (M1 ACT & M2 Diffusion): demo_rgb [11,224,224,3], chunks [C,16,7], pad roundtrip
     - visual_programs (M3): frames + ordered DSL
     - dynamics (M4): N+1 states for N actions
     - ditto_reference (DITTO): RGB-D + calibration

Usage:
    python scripts/warehouse_design/local_sample/verify_local_warehouse.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SCRIPT_DIR / "warehouse_root"
RELEASE_ID = "dev-v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle_npz(root: Path, bundle_key: str) -> dict[str, np.ndarray]:
    bundle_path = root / bundle_key
    meta = json.loads(bundle_path.read_text())
    npz_path = bundle_path.parent / meta["payload_file"]
    assert sha256_file(npz_path) == meta["payload_sha256"], f"Checksum mismatch: {npz_path}"
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify(root: Path = DEFAULT_ROOT) -> int:
    rel_dir = root / "releases" / RELEASE_ID
    ready_path = rel_dir / "READY.json"
    manifest_path = rel_dir / "manifest.json"
    assert ready_path.is_file(), f"Missing {ready_path}"
    assert manifest_path.is_file(), f"Missing {manifest_path}"

    ready = json.loads(ready_path.read_text())
    assert ready["ready"] is True
    assert ready["manifest_sha256"] == sha256_file(manifest_path), "manifest.json digest mismatch"

    manifest = json.loads(manifest_path.read_text())
    print(f"[1/4] Verified READY.json + manifest.json for release '{RELEASE_ID}'")
    for name, info in manifest["artifacts"].items():
        fpath = root / info["relative_path"]
        assert fpath.is_file(), f"Missing artifact: {fpath}"
        assert sha256_file(fpath) == info["sha256"], f"SHA-256 mismatch for {name}"
    print(f"      All {len(manifest['artifacts'])} Parquet artifacts passed SHA-256 verification.")

    # 2. Check ingest_event QC counts
    ingest_tbl = pq.read_table(root / manifest["artifacts"]["ingest_event"]["relative_path"]).to_pylist()
    statuses = {}
    for row in ingest_tbl:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    assert statuses.get("quarantined", 0) >= 1, "Expected at least 1 quarantined test record"
    print(f"[2/4] Staging QC events verified: {statuses}")

    # 3. Check split & sealed isolation
    members = pq.read_table(root / manifest["artifacts"]["release_member"]["relative_path"]).to_pylist()
    train_garments = {m["garment_group"] for m in members if m["split"] == "train"}
    val_garments = {m["garment_group"] for m in members if m["split"] == "val"}
    overlap = train_garments & val_garments
    assert not overlap, f"Cross-split garment leakage detected: {overlap}"
    assert all(m["split"] != "sealed" for m in members), "Sealed take leaked into dev release_member!"
    sealed_files = list((root / "evaluation/one_demo").rglob("*.npz"))
    assert len(sealed_files) >= 1, "Expected isolated sealed take under evaluation/one_demo/"
    print(f"[3/4] Split & sealed isolation passed (0 garment overlap, {len(sealed_files)} sealed take isolated).")

    # 4. Exercise DataLoader reads on all 4 Gold feeds
    # M1/M2 policy_pairs
    pp_train = pq.read_table(rel_dir / "train/policy_pairs/part-000.parquet").to_pylist()
    assert len(pp_train) >= 1
    pair = pp_train[0]
    demo_arrs = load_bundle_npz(root, pair["demo_bundle_key"])
    exec_arrs = load_bundle_npz(root, pair["exec_bundle_key"])
    assert demo_arrs["demo_rgb"].shape == (11, 224, 224, 3)
    actions, chunks, pad = exec_arrs["actions"], exec_arrs["action_chunks"], exec_arrs["chunk_pad"]
    assert chunks.shape[1:] == (16, 14), f"Expected bimanual (16, 14) chunks, got {chunks.shape[1:]}"
    assert np.allclose(chunks[~pad], actions), "Chunk/pad roundtrip failed"
    print(f"[4/4] Feed checks passed (2-hand 14-D bimanual):")
    print(f"      - policy_pairs (M1/M2): demo_rgb={demo_arrs['demo_rgb'].shape}, chunks={chunks.shape}, roundtrip=OK")

    # M3 visual_programs + skill_steps
    vp_train = pq.read_table(rel_dir / "train/visual_programs/part-000.parquet").to_pylist()
    assert len(vp_train) >= 1 and "grasp" in vp_train[0]["dsl_program"]
    sk_train = pq.read_table(rel_dir / "train/skill_steps/part-000.parquet").to_pylist()
    assert len(sk_train) >= 1
    assert {r["skill_name"] for r in sk_train}.issubset({"grasp", "fold", "smooth", "release"})
    assert {r["hand"] for r in sk_train}.issubset({"L", "R", "LR", "none"})
    assert {r["program_id"] for r in sk_train}.issubset({r["program_id"] for r in vp_train})
    print(f"      - visual_programs (M3): {len(vp_train)} train program(s), {len(sk_train)} skill_steps (OK)")

    # M4 dynamics
    dyn_train = pq.read_table(rel_dir / "train/dynamics/part-000.parquet").to_pylist()
    assert len(dyn_train) >= 1
    dyn_arrs = load_bundle_npz(root, dyn_train[0]["bundle_key"])
    assert len(dyn_arrs["states"]) == len(dyn_arrs["actions"]) + 1, "N+1 state alignment failed"
    print(f"      - dynamics (M4): states={dyn_arrs['states'].shape}, actions={dyn_arrs['actions'].shape} (N+1 OK)")

    # DITTO reference
    ditto = pq.read_table(rel_dir / "reference/ditto_reference/part-000.parquet").to_pylist()
    assert len(ditto) >= 1
    ditto_arrs = load_bundle_npz(root, ditto[0]["bundle_key"])
    assert "depth" in ditto_arrs and "intrinsics" in ditto_arrs
    print(f"      - ditto_reference: rgb={ditto_arrs['rgb'].shape}, depth={ditto_arrs['depth'].shape}, intrinsics=OK")

    print("\nALL LOCAL WAREHOUSE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
