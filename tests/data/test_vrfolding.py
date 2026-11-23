import json

import numpy as np
import pytest

from zupa.data.vrfolding import (
    _quat_to_rotvec,
    frames_to_actions,
    group_vr_frames,
    load_vrfolding,
    normalize_trajectory,
    subsample,
    vr_frame_to_ee,
    write_vrfolding_subset,
)
from zupa.interfaces.constants import DEMO_FRAMES, MAX_D_POS, MAX_D_ROT


def _vr_frame(wrist_pos, grip=-1, hand="right"):
    """A synthetic real-schema VR-Folding frame: 25 hand joints, wrist = joint 0."""
    pos = np.zeros((25, 3), dtype=float)
    pos[0] = wrist_pos
    eul = np.zeros((25, 3), dtype=float)
    return {
        "hand_pose": {f"{hand}_hand_pos": pos.tolist(), f"{hand}_hand_euler": eul.tolist()},
        "grip_vertex_id": {f"{hand}_grip_vertex_id": [grip]},
    }


def test_frames_to_actions_count_and_delta():
    frames = [
        {"pos": [0.0, 0.0, 0.0], "rot": [0, 0, 0], "gripper": 0.0},
        {"pos": [0.02, 0.0, 0.0], "rot": [0, 0, 0.1], "gripper": 1.0},
    ]
    actions = frames_to_actions(frames)
    assert len(actions) == 1  # N frames -> N-1 actions
    assert actions[0]["d_pos"][0] == 0.02
    assert actions[0]["gripper"] == 1.0  # taken from the destination frame


def test_delta_clipping():
    frames = [
        {"pos": [0.0, 0.0, 0.0], "rot": [0, 0, 0], "gripper": 0},
        {"pos": [10.0, 0.0, 0.0], "rot": [9.0, 0, 0], "gripper": 0},
    ]
    a = frames_to_actions(frames)[0]
    assert a["d_pos"][0] == MAX_D_POS
    assert a["d_rot"][0] == MAX_D_ROT


def test_quat_to_rotvec_identity_and_90deg():
    assert np.allclose(_quat_to_rotvec(np.array([1.0, 0, 0, 0])), np.zeros(3))
    # 90 deg about z: w = cos(45)=0.7071, z = sin(45)=0.7071 -> angle ~ pi/2 about +z
    rv = _quat_to_rotvec(np.array([0.70710678, 0, 0, 0.70710678]))
    assert np.allclose(rv, [0, 0, np.pi / 2], atol=1e-6)


def test_gripper_bool_coercion():
    frames = [
        {"pos": [0, 0, 0], "quat": [1, 0, 0, 0], "gripper": False},
        {"pos": [0, 0, 0], "quat": [1, 0, 0, 0], "gripper": True},
    ]
    assert frames_to_actions(frames)[0]["gripper"] == 1.0


def test_subsample_keeps_first_last_and_length():
    seq = list(range(100))
    out = subsample(seq, DEMO_FRAMES)
    assert len(out) == DEMO_FRAMES
    assert out[0] == 0 and out[-1] == 99


def test_normalize_trajectory_shape():
    rec = normalize_trajectory({"category": "shirt", "procedure": "fold", "frames": [
        {"pos": [0, 0, 0.3], "rot": [0, 0, 0], "gripper": 0},
        {"pos": [0.01, 0, 0.3], "rot": [0, 0, 0], "gripper": 1},
    ]})
    assert rec["garment"] == "shirt"
    assert rec["procedure"] == "fold"
    assert rec["source"] == "vrfolding"
    assert len(rec["actions"]) == 1
    assert len(rec["demo_frames"]) == 2  # fewer than DEMO_FRAMES -> kept as-is


def test_load_vrfolding_stats_and_gate(tmp_path):
    recs = [
        {"category": "shirt", "frames": [
            {"pos": [0, 0, 0], "gripper": 0}, {"pos": [0.01, 0, 0], "gripper": 1}]},
        {"category": "towel", "frames": [{"pos": [0, 0, 0], "gripper": 0}]},  # 1 frame -> no action
    ]
    p = tmp_path / "traj.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    _records, stats = load_vrfolding(p)
    assert stats["total"] == 2
    assert stats["passed"] == 1
    assert stats["failed"] == 1
    assert stats["pass_rate"] == 0.5


def test_zarr_store_read(tmp_path):
    # VR-Folding ships as zarr; exercise that read path on a real store.
    zarr = pytest.importorskip("zarr")
    store = tmp_path / "store.zarr"
    root = zarr.open(str(store), mode="w")
    for name in ("shirt_0", "pants_0"):
        g = root.create_group(name)
        g.array("pos", np.cumsum(np.full((6, 3), 0.01), axis=0))
        g.array("rot", np.zeros((6, 3)))
        g.array("gripper", np.array([0, 0, 1, 1, 1, 0.0]))
    records, stats = load_vrfolding(store)
    assert stats["total"] == 2
    assert stats["pass_rate"] == 1.0
    assert all(r["source"] == "vrfolding" for r in records)


def test_field_overrides():
    rec = normalize_trajectory(
        {"obj": "shirt", "trajectory": [
            {"hand_pos": [0, 0, 0], "pinch": 0}, {"hand_pos": [0.01, 0, 0], "pinch": 1}]},
        frames_field="trajectory", pos_field="hand_pos", grip_field="pinch",
        garment_field="obj",
    )
    assert rec["garment"] == "shirt"
    assert len(rec["actions"]) == 1
    assert rec["actions"][0]["gripper"] == 1.0


# --- real VR-Folding (GarmentTracking) schema -------------------------------

def test_vr_frame_to_ee_uses_wrist_and_grip():
    f = _vr_frame([0.1, 0.2, 0.3], grip=42)       # grasping
    ee = vr_frame_to_ee(f, hand="right")
    assert ee["pos"] == [0.1, 0.2, 0.3]            # wrist (joint 0)
    assert ee["gripper"] == 1.0                     # grip vertex set
    assert ee["rot"] == [0.0, 0.0, 0.0]            # zero euler -> zero rotvec


def test_vr_frame_grip_absent_is_open():
    ee = vr_frame_to_ee(_vr_frame([0, 0, 0], grip=-1), hand="right")
    assert ee["gripper"] == 0.0


def test_group_vr_frames_orders_and_splits_by_take():
    named = [
        ("00068_Tshirt_000000_000001", _vr_frame([0.01, 0, 0])),  # out of order
        ("00068_Tshirt_000000_000000", _vr_frame([0.00, 0, 0], grip=5)),
        ("00070_Pants_000000_000000", _vr_frame([1.0, 0, 0])),    # different take
    ]
    recs = group_vr_frames(named, hand="right")
    assert len(recs) == 2
    tshirt = next(r for r in recs if r["category"] == "Tshirt")
    assert r0_before_r1(tshirt)  # frame 0 then frame 1
    assert tshirt["procedure"] == "fold"


def r0_before_r1(rec):
    return rec["frames"][0]["pos"] == [0.0, 0.0, 0.0] and rec["frames"][1]["pos"] == [0.01, 0.0, 0.0]


def test_real_schema_zarr_end_to_end(tmp_path):
    zarr = pytest.importorskip("zarr")
    store = tmp_path / "vr.zarr"
    root = zarr.open(str(store), mode="w")
    # Two frames of one take; wrist moves, grasp engages on frame 1.
    for fi, (x, grip) in enumerate([(0.0, -1), (0.02, 77)]):
        g = root.create_group(f"00068_Tshirt_000000_{fi:06d}")
        hp = g.create_group("hand_pose")
        pos = np.zeros((25, 3)); pos[0, 0] = x
        hp.array("right_hand_pos", pos)
        hp.array("right_hand_euler", np.zeros((25, 3)))
        gv = g.create_group("grip_vertex_id")
        gv.array("right_grip_vertex_id", np.array([grip]))
    records, stats = load_vrfolding(store, hand="right")
    assert stats["total"] == 1
    assert stats["pass_rate"] == 1.0
    rec = records[0]
    assert rec["source"] == "vrfolding"
    assert rec["actions"][0]["d_pos"][0] == pytest.approx(0.02)
    assert rec["actions"][0]["gripper"] == 1.0  # grasp on destination frame


def test_emit_subset_drops_bulk_and_reingest_matches(tmp_path):
    zarr = pytest.importorskip("zarr")
    src = tmp_path / "full.zarr"
    root = zarr.open(str(src), mode="w")
    for fi, (x, grip) in enumerate([(0.0, -1), (0.02, 77)]):
        g = root.create_group(f"00068_Tshirt_000000_{fi:06d}")
        hp = g.create_group("hand_pose")
        pos = np.zeros((25, 3)); pos[0, 0] = x
        hp.array("right_hand_pos", pos)
        hp.array("right_hand_euler", np.zeros((25, 3)))
        gv = g.create_group("grip_vertex_id")
        gv.array("right_grip_vertex_id", np.array([grip]))
        # bulk group that the subset must drop:
        g.create_group("point_cloud").array("point", np.zeros((30000, 3)))

    out = tmp_path / "subset.zarr"
    stats = write_vrfolding_subset(src, out)
    assert stats["frames"] == 2

    # subset kept hand_pose + grip, dropped point_cloud
    sub_root = zarr.open(str(out), mode="r")
    frame0 = dict(dict(sub_root.groups())["00068_Tshirt_000000_000000"].groups())
    assert "hand_pose" in frame0 and "grip_vertex_id" in frame0
    assert "point_cloud" not in frame0

    # re-ingesting the subset gives the same records as the full store
    full_recs, _ = load_vrfolding(src, hand="right")
    sub_recs, _ = load_vrfolding(out, hand="right")
    assert full_recs[0]["actions"] == sub_recs[0]["actions"]
