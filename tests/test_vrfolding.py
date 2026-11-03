import json

import numpy as np
import pytest

from zupa.data.vrfolding import (
    _quat_to_rotvec,
    frames_to_actions,
    load_vrfolding,
    normalize_trajectory,
    subsample,
)
from zupa.interfaces.constants import DEMO_FRAMES, MAX_D_POS, MAX_D_ROT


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
