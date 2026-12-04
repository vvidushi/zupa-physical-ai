"""Unit tests for interfaces.loaders.load_demo() against staged Gold releases."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from interfaces.constants import DEMO_FRAMES
from interfaces.loaders import HeldOutLeakError, load_demo
from interfaces.schema import Demo


def _make_fake_release(tmp_path: Path, *, include_sealed: bool = False) -> Path:
    rel = tmp_path / "releases" / "prod-v1"
    (rel / "catalog").mkdir(parents=True)
    (rel / "bundles" / "flatnfold").mkdir(parents=True)
    (rel / "bundles" / "softgym").mkdir(parents=True)
    (rel / "landmarks").mkdir(parents=True)
    (rel / "READY.json").write_text(json.dumps({"ready": True, "release_id": "prod-v1"}))

    # Flat'n'Fold human demo bundle
    fnf_key = "releases/prod-v1/bundles/flatnfold/ep_fnf_0000.npz"
    np.savez_compressed(
        tmp_path / fnf_key,
        states=np.ones((40, 15), dtype=np.float32),
        actions=np.full((39, 14), 0.01, dtype=np.float32),
        rgb=np.full((16, 64, 64, 3), 120, dtype=np.uint8),
        depth=np.full((16, 64, 64), 1500, dtype=np.uint16),  # 1.5 m in mm
    )
    (rel / "landmarks" / "ep_fnf_0000.json").write_text(
        json.dumps({"collar": {"xyz": [0.0, 0.25, 0.01], "uv": [32.0, 10.0], "visible": True}})
    )

    # SoftGym bundle
    sg_key = "releases/prod-v1/bundles/softgym/ep_sg_0000.npz"
    np.savez_compressed(
        tmp_path / sg_key,
        states=np.zeros((26, 15), dtype=np.float32),
        actions=np.zeros((25, 14), dtype=np.float32),
        rgb=np.full((16, 64, 64, 3), 80, dtype=np.uint8),
        depth=np.full((16, 64, 64), 1000, dtype=np.uint16),
    )

    episodes = [
        {
            "episode_id": "ep_fnf_0000",
            "source_name": "flatnfold",
            "procedure_id": "fold_tshirt_basic",
            "garment_group": "fnf_sstshirt_01",
            "n_frames": 40,
            "n_actions": 39,
            "fps": 10.0,
            "bundle_key": fnf_key,
        },
        {
            "episode_id": "ep_sg_0000",
            "source_name": "softgym",
            "procedure_id": "fold_tshirt_basic",
            "garment_group": "sg_tshirt_01",
            "n_frames": 26,
            "n_actions": 25,
            "fps": 10.0,
            "bundle_key": sg_key,
        },
    ]
    members = [
        {
            "episode_id": "ep_fnf_0000",
            "procedure_id": "fold_tshirt_basic",
            "garment_group": "fnf_sstshirt_01",
            "split": "test" if include_sealed else "train",
        },
        {
            "episode_id": "ep_sg_0000",
            "procedure_id": "fold_tshirt_basic",
            "garment_group": "sg_tshirt_01",
            "split": "val",
        },
    ]
    pq.write_table(pa.Table.from_pylist(episodes), rel / "catalog" / "episode.parquet")
    pq.write_table(pa.Table.from_pylist(members), rel / "catalog" / "release_member.parquet")
    return rel


def test_load_demo_prefers_flatnfold_and_populates_obs_and_tracks(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    demo = load_demo("fold_tshirt_basic", take=0, prod_dir=rel)

    assert isinstance(demo, Demo)
    assert demo.source == "flatnfold"
    assert demo.episode_id == "ep_fnf_0000"
    assert demo.garment_id == "fnf_sstshirt_01"
    assert len(demo.frames) == DEMO_FRAMES
    assert demo.frames[0].rgb["cam_top"].shape == (64, 64, 3)
    assert demo.frames[0].rgb["cam_top"].dtype == np.uint8
    assert demo.frames[0].depth["cam_top"].dtype == np.float32
    assert np.allclose(demo.frames[0].depth["cam_top"], 1.5)
    assert demo.states is not None and demo.states.shape == (40, 15)
    assert demo.actions is not None and demo.actions.shape == (39, 14)
    assert demo.landmarks is not None and "collar" in demo.landmarks
    assert np.allclose(demo.frames[0].landmarks["collar"].xyz, [0.0, 0.25, 0.01])


def test_load_demo_filters_by_source_and_split(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    demo = load_demo("fold_tshirt_basic", take=0, prod_dir=rel, source="softgym", split="val")
    assert demo.source == "softgym"
    assert demo.episode_id == "ep_sg_0000"


def test_load_demo_selects_a_stable_development_episode_id(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    assert load_demo("fold_tshirt_basic", prod_dir=rel, episode_id="ep_sg_0000").take == 1
    with pytest.raises(KeyError, match="matching development demos"):
        load_demo("fold_tshirt_basic", prod_dir=rel, episode_id="ep_sg_0000", split="train")
    with pytest.raises(ValueError, match="or take"):
        load_demo("fold_tshirt_basic", take=1, prod_dir=rel, episode_id="ep_sg_0000")


def test_load_demo_uses_explicit_full_rate_hand_overlay(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    overlay = tmp_path / "annotations"
    (overlay / "hands").mkdir(parents=True)
    t = np.array([0.0, 0.03, 0.04, 0.10])
    track = {"t": t}
    for hand in ("left", "right"):
        track[f"{hand}_pos"] = np.ones((4, 3))
        track[f"{hand}_rot"] = np.zeros((4, 3))
        track[f"{hand}_gripper"] = np.array([0, 1, 0, 0])
    np.savez(overlay / "hands" / "ep_fnf_0000.npz", **track)
    demo = load_demo("fold_tshirt_basic", prod_dir=rel, annotations_dir=overlay)
    assert demo.hands is not None
    np.testing.assert_array_equal(demo.hands["left"].gripper, [0, 1, 0, 0])
    np.testing.assert_allclose(demo.hands["left"].t, t)
    assert demo.frames[-1].t == pytest.approx(t[-1])
    assert demo.states.shape == (40, 15)
    assert load_demo("fold_tshirt_basic", prod_dir=rel).hands is None


def test_unlisted_episode_is_not_exposed(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    table = pq.read_table(rel / "catalog" / "release_member.parquet")
    pq.write_table(table.slice(1), rel / "catalog" / "release_member.parquet")
    demo = load_demo("fold_tshirt_basic", prod_dir=rel)
    assert demo.episode_id == "ep_sg_0000"


def test_load_demo_rejects_sealed_split_and_bad_args(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    with pytest.raises(HeldOutLeakError):
        load_demo("fold_tshirt_basic", prod_dir=rel, split="test")
    with pytest.raises(IndexError):
        load_demo("fold_tshirt_basic", take=99, prod_dir=rel)
    with pytest.raises(KeyError):
        load_demo("nonexistent_proc", prod_dir=rel)

    bad_rel = _make_fake_release(tmp_path / "leaked", include_sealed=True)
    with pytest.raises(HeldOutLeakError):
        load_demo("fold_tshirt_basic", prod_dir=bad_rel)
