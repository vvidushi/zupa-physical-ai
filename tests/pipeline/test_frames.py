"""Tracker frame -> simulator frame conversion (interfaces/frames.py) and load_demo(frame=...)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from interfaces import frames as fr
from interfaces.loaders import load_demo
from scipy.spatial.transform import Rotation
from test_load_demo import _make_fake_release

RNG = np.random.default_rng(0)


def test_point_round_trips():
    p = RNG.uniform(-2.0, 2.0, size=(50, 3))
    np.testing.assert_allclose(fr.points_to_raw(fr.points_to_sim(p)), p, atol=1e-12)


def test_table_lands_at_z0_and_up_points_up():
    on_table = np.c_[RNG.uniform(-0.5, 0.5, 20), np.full(20, fr.TABLE_Y_RAW), RNG.uniform(-1.2, -0.5, 20)]
    np.testing.assert_allclose(fr.points_to_sim(on_table)[:, 2], 0.0, atol=1e-12)
    above = on_table + [0.0, 0.10, 0.0]                      # 10 cm above the table (raw y up)
    np.testing.assert_allclose(fr.points_to_sim(above)[:, 2], 0.10 * fr.SCALE, atol=1e-12)
    np.testing.assert_allclose(fr.points_to_sim(fr.RAW_ORIGIN), fr.SIM_ORIGIN, atol=1e-12)


def test_rotation_is_proper_and_only_positions_are_scaled():
    assert np.isclose(np.linalg.det(fr.R_RAW_TO_SIM), 1.0)
    rv = Rotation.random(30, random_state=1).as_rotvec()
    d = RNG.normal(size=(30, 3))
    np.testing.assert_allclose(np.linalg.norm(fr.displacements_to_sim(d), axis=1),
                               fr.SCALE * np.linalg.norm(d, axis=1))
    np.testing.assert_allclose(np.linalg.norm(fr.rotation_deltas_to_sim(rv), axis=1),
                               np.linalg.norm(rv, axis=1))
    got = Rotation.from_rotvec(fr.orientations_to_sim(rv)).as_matrix()
    np.testing.assert_allclose(got, fr.R_RAW_TO_SIM @ Rotation.from_rotvec(rv).as_matrix(), atol=1e-12)


def _release_style_track(n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """States and actions built the way build_prod_from_raw builds them, unclipped steps."""
    q = Rotation.from_rotvec(np.cumsum(RNG.normal(scale=0.05, size=(n, 3)), axis=0))
    pos = np.cumsum(RNG.normal(scale=0.01, size=(n, 3)), axis=0) + fr.RAW_ORIGIN
    states = np.zeros((n, 15))
    actions = np.zeros((n - 1, 14))
    for o in (0, 7):
        states[:, o:o + 3], states[:, o + 3:o + 6] = pos, q.as_rotvec()
        actions[:, o:o + 3] = np.diff(pos, axis=0)
        actions[:, o + 3:o + 6] = (q[1:] * q[:-1].inv()).as_rotvec()
    return states, actions


def test_converted_actions_still_match_converted_states():
    states, actions = _release_style_track()
    s, a = fr.states_to_sim(states), fr.actions_to_sim(actions)
    for o in (0, 7):
        np.testing.assert_allclose(a[:, o:o + 3], np.diff(s[:, o:o + 3], axis=0), atol=1e-6)
        q = Rotation.from_rotvec(s[:, o + 3:o + 6].astype(float))
        np.testing.assert_allclose(Rotation.from_rotvec(a[:, o + 3:o + 6].astype(float)).as_matrix(),
                                   (q[1:] * q[:-1].inv()).as_matrix(), atol=1e-5)


def _with_hands(tmp_path: Path) -> tuple[Path, Path]:
    rel = _make_fake_release(tmp_path)
    overlay = tmp_path / "annotations"
    (overlay / "hands").mkdir(parents=True)
    track = {"t": np.linspace(0.0, 1.0, 5)}
    for hand in ("left", "right"):
        track[f"{hand}_pos"] = RNG.normal(size=(5, 3)).astype(np.float32)
        track[f"{hand}_rot"] = Rotation.random(5, random_state=2).as_rotvec().astype(np.float32)
        track[f"{hand}_gripper"] = np.array([0, 1, 1, 0, 0], dtype=np.float32)
    np.savez(overlay / "hands" / "ep_fnf_0000.npz", **track)
    (overlay / "landmarks").mkdir()
    (overlay / "landmarks" / "ep_fnf_0000.json").write_text(
        '{"collar": {"xyz": [0.09, -1.266, -0.6], "visible": true}}')
    return rel, overlay


def test_load_demo_sim_frame_converts_everything_together(tmp_path: Path):
    rel, overlay = _with_hands(tmp_path)
    raw = load_demo("fold_tshirt_basic", prod_dir=rel, annotations_dir=overlay)
    sim = load_demo("fold_tshirt_basic", prod_dir=rel, annotations_dir=overlay, frame="sim")
    np.testing.assert_allclose(sim.states, fr.states_to_sim(raw.states), atol=1e-6)
    np.testing.assert_allclose(sim.actions, fr.actions_to_sim(raw.actions), atol=1e-6)
    for hand in ("left", "right"):
        np.testing.assert_allclose(sim.hands[hand].pos, fr.points_to_sim(raw.hands[hand].pos), atol=1e-6)
        np.testing.assert_allclose(sim.hands[hand].rot, fr.orientations_to_sim(raw.hands[hand].rot), atol=1e-6)
        np.testing.assert_array_equal(sim.hands[hand].gripper, raw.hands[hand].gripper)
        np.testing.assert_array_equal(sim.hands[hand].t, raw.hands[hand].t)
    collar = sim.frames[0].landmarks["collar"].xyz
    np.testing.assert_allclose(collar, fr.points_to_sim(raw.landmarks["collar"].xyz), atol=1e-6)
    assert collar[2] == pytest.approx(0.0, abs=1e-6)          # a landmark on the table stays on the table
    np.testing.assert_array_equal(sim.landmarks["collar"].xyz, collar)
    np.testing.assert_array_equal(sim.frames[0].rgb["cam_top"], raw.frames[0].rgb["cam_top"])


def test_load_demo_raw_is_the_default_and_softgym_is_unchanged(tmp_path: Path):
    rel = _make_fake_release(tmp_path)
    default = load_demo("fold_tshirt_basic", prod_dir=rel)
    np.testing.assert_array_equal(default.states, np.ones((40, 15), dtype=np.float32))
    sg = [load_demo("fold_tshirt_basic", prod_dir=rel, source="softgym", frame=f) for f in ("raw", "sim")]
    np.testing.assert_array_equal(sg[0].states, sg[1].states)
    np.testing.assert_array_equal(sg[0].actions, sg[1].actions)
    with pytest.raises(ValueError, match="frame must be"):
        load_demo("fold_tshirt_basic", prod_dir=rel, frame="world")
