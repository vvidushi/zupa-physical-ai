"""Adapter: real VR-Folding trajectories -> our delta-action demo representation.

VR-Folding (Xue et al., GarmentTracking, CVPR 2023; HF: robotflow/vr-folding) is
hand-garment folding/unfolding recorded in VR, stored in zarr: per-trajectory
garment point clouds + per-frame hand pose. For ZUPA it is a one-shot demo /
training source — we need the HAND trajectory as a sequence of end-effector delta
actions in our frozen `Action` contract (d_pos, d_rot axis-angle, gripper), then
subsampled to the DEMO_FRAMES=11 demo representation (matches DITTO subsampling,
shared with Model 1 and Model 2).

Like the BiFold / Flat'n'Fold adapters this is **format-adaptive**: the exact
released field/array names must be verified against the real drop (HF README +
GarmentTracking repo), so we auto-detect the common shapes and let the caller
override with explicit field names. Rotations are accepted as 3-vectors
(axis-angle / rotation vector) or 4-vectors (quaternion, wxyz); deltas are
clipped to MAX_D_POS / MAX_D_ROT.

NOT in scope here (perception / heavier ingest): decoding garment point clouds to
`Obs`, masks, landmarks, the `obs/` zarr. This adapter stops at normalized
delta-action demo records + stats, which is what makes the ingest runnable and
gated before/independently of the 80 GB zarr decode.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from zupa.interfaces.constants import DEMO_FRAMES, MAX_D_POS, MAX_D_ROT

# Field names real VR trajectory records commonly use, tried in order.
COMMON_FRAMES_FIELDS: tuple[str, ...] = (
    "frames", "trajectory", "steps", "sequence", "poses",
)
COMMON_POS_FIELDS: tuple[str, ...] = (
    "pos", "position", "hand_pos", "ee_pos", "translation", "xyz", "t",
)
COMMON_ROT_FIELDS: tuple[str, ...] = (
    "rot", "rotation", "hand_rot", "ee_rot", "quat", "orientation", "axis_angle",
)
COMMON_GRIP_FIELDS: tuple[str, ...] = (
    "gripper", "grip", "grasp", "pinch", "closed", "hold",
)
COMMON_GARMENT_FIELDS: tuple[str, ...] = (
    "garment", "garment_id", "category", "object", "cloth", "id", "uid",
)
COMMON_PROC_FIELDS: tuple[str, ...] = (
    "procedure", "procedure_id", "task", "action_type", "label", "motion",
)


def _first(record: dict, fields: tuple[str, ...]) -> Any:
    for f in fields:
        if record.get(f) is not None:
            return record[f]
    return None


def _as_vec(value: Any) -> np.ndarray | None:
    if isinstance(value, (list, tuple)) and len(value) in (3, 4):
        return np.asarray(value, dtype=np.float64)
    return None


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) -> rotation vector (axis-angle), numpy-only."""
    q = q / (np.linalg.norm(q) + 1e-12)
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 0.0))
    if s < 1e-8:
        return np.zeros(3)
    axis = q[1:] / s
    return axis * angle


def _rotvec(value: Any) -> np.ndarray:
    """Coerce a rotation to a 3-vector: pass 3-vecs through, quats -> rotvec."""
    v = _as_vec(value)
    if v is None:
        return np.zeros(3)
    return v if len(v) == 3 else _quat_to_rotvec(v)


def _gripper(value: Any) -> float:
    """Coerce gripper to [0, 1]: bool/0-1/float all accepted; clipped."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(np.clip(value, 0.0, 1.0))
    v = _as_vec(value)
    if v is not None and len(v) >= 1:
        return float(np.clip(v[0], 0.0, 1.0))
    return 0.0


def _frame_fields(frame: dict, pos_f, rot_f, grip_f) -> tuple[np.ndarray, np.ndarray, float]:
    pos = _as_vec(_first(frame, (pos_f,) if pos_f else COMMON_POS_FIELDS))
    pos = pos[:3] if pos is not None else np.zeros(3)
    rot = _rotvec(_first(frame, (rot_f,) if rot_f else COMMON_ROT_FIELDS))
    grip = _gripper(_first(frame, (grip_f,) if grip_f else COMMON_GRIP_FIELDS))
    return pos, rot, grip


def frames_to_actions(
    frames: list[dict],
    pos_field: str | None = None,
    rot_field: str | None = None,
    grip_field: str | None = None,
) -> list[dict]:
    """Per-frame absolute pose -> per-step clipped delta actions in our contract.

    Action t is the move from frame t to frame t+1, so N frames give N-1 actions.
    gripper is taken from the destination frame (the command being reached).
    """
    parsed = [_frame_fields(f, pos_field, rot_field, grip_field) for f in frames]
    actions: list[dict] = []
    for i in range(len(parsed) - 1):
        p0, r0, _ = parsed[i]
        p1, r1, g1 = parsed[i + 1]
        d_pos = np.clip(p1 - p0, -MAX_D_POS, MAX_D_POS)
        d_rot = np.clip(r1 - r0, -MAX_D_ROT, MAX_D_ROT)
        actions.append({
            "d_pos": d_pos.tolist(),
            "d_rot": d_rot.tolist(),
            "gripper": g1,
        })
    return actions


def subsample(seq: list, n: int) -> list:
    """Evenly subsample to n items, keeping first and last (DITTO-style)."""
    if n <= 0 or not seq:
        return []
    if len(seq) <= n:
        return list(seq)
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return [seq[i] for i in idx]


def normalize_trajectory(
    record: dict,
    index: int = 0,
    frames_field: str | None = None,
    pos_field: str | None = None,
    rot_field: str | None = None,
    grip_field: str | None = None,
    garment_field: str | None = None,
    proc_field: str | None = None,
) -> dict:
    """Normalize one raw VR-Folding trajectory to a demo-action record.

    Returns {procedure, garment, source, n_raw_frames, actions, demo_frames,
    meta}. `demo_frames` is the DEMO_FRAMES-subsampled frame list (absolute
    poses) for the demo representation; `actions` are clipped deltas over the
    full trajectory.
    """
    raw_frames = _first(record, (frames_field,) if frames_field else COMMON_FRAMES_FIELDS)
    frames = list(raw_frames) if isinstance(raw_frames, list) else []

    garment = _first(record, (garment_field,) if garment_field else COMMON_GARMENT_FIELDS)
    garment = str(garment) if garment is not None else f"vrfolding_{index}"
    procedure = _first(record, (proc_field,) if proc_field else COMMON_PROC_FIELDS)
    procedure = str(procedure) if procedure is not None else "fold"

    actions = frames_to_actions(frames, pos_field, rot_field, grip_field)
    demo_frames = [
        {
            "pos": p.tolist(), "rot": r.tolist(), "gripper": g,
        }
        for p, r, g in (
            _frame_fields(f, pos_field, rot_field, grip_field)
            for f in subsample(frames, DEMO_FRAMES)
        )
    ]
    return {
        "procedure": procedure,
        "garment": garment,
        "source": "vrfolding",
        "n_raw_frames": len(frames),
        "actions": actions,
        "demo_frames": demo_frames,
        "meta": {k: v for k, v in record.items() if k not in COMMON_FRAMES_FIELDS},
    }


def _read_zarr(path: Path) -> list[dict]:
    """Best-effort read of a VR-Folding zarr store into trajectory records.

    Each top-level group is one trajectory; arrays named like a pos/rot/gripper
    field become per-frame columns. Field names must be verified against the real
    release; override via the ingest CLI if auto-detect misses.
    """
    import zarr  # local import: only needed for the real drop

    root = zarr.open(str(path), mode="r")
    records: list[dict] = []
    groups = list(root.groups()) if hasattr(root, "groups") else []
    for name, grp in groups:
        arrays = {k: np.asarray(v) for k, v in grp.arrays()} if hasattr(grp, "arrays") else {}
        pos = next((arrays[k] for k in COMMON_POS_FIELDS if k in arrays), None)
        if pos is None:
            continue
        rot = next((arrays[k] for k in COMMON_ROT_FIELDS if k in arrays), None)
        grip = next((arrays[k] for k in COMMON_GRIP_FIELDS if k in arrays), None)
        frames = []
        for i in range(len(pos)):
            f: dict[str, Any] = {"pos": pos[i].tolist()}
            if rot is not None and i < len(rot):
                f["rot"] = rot[i].tolist()
            if grip is not None and i < len(grip):
                f["gripper"] = float(np.ravel(grip[i])[0])
            frames.append(f)
        records.append({"garment": name, "frames": frames})
    return records


def _raw_records(path: Path) -> list[dict]:
    """Load raw records from a zarr store, a JSONL/JSON file, or a directory."""
    if path.is_dir() and (
        path.suffix == ".zarr" or (path / ".zgroup").exists() or (path / ".zattrs").exists()
    ):
        return _read_zarr(path)
    if path.is_dir():
        out: list[dict] = []
        for p in sorted([*path.glob("*.json"), *path.glob("*.jsonl")]):
            out.extend(_raw_records(p))
        return out
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("trajectories", "data", "records", "items", "samples"):
            if isinstance(data.get(key), list):
                return data[key]
        if data and all(isinstance(v, dict) for v in data.values()):
            return list(data.values())
    raise ValueError(f"unrecognized VR-Folding shape in {path}")


def load_vrfolding(path: Path, **fields: str | None) -> tuple[list[dict], dict]:
    """Load + normalize trajectories. Returns (records, stats).

    Gate (mirrors the BiFold/Flat'n'Fold ingests): a trajectory "passes" when it
    yields at least one valid delta action (>=2 frames). stats.pass_rate is the
    share that pass.
    """
    raw = _raw_records(path)
    records = [normalize_trajectory(r, i, **fields) for i, r in enumerate(raw)]
    passed = sum(1 for r in records if r["actions"])
    total_frames = sum(r["n_raw_frames"] for r in records)
    stats = {
        "total": len(records),
        "passed": passed,
        "failed": len(records) - passed,
        "pass_rate": (passed / len(records)) if records else 0.0,
        "frames_total": total_frames,
        "actions_total": sum(len(r["actions"]) for r in records),
        "mean_frames": (total_frames / len(records)) if records else 0.0,
    }
    return records, stats


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(p.read_bytes())
    elif path.exists():
        h.update(path.read_bytes())
    return h.hexdigest()


__all__ = [
    "COMMON_FRAMES_FIELDS",
    "frames_to_actions",
    "load_vrfolding",
    "normalize_trajectory",
    "sha256_of",
    "subsample",
]
