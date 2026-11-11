"""DITTO baseline: rigid alignment, demo segmentation, and an end-to-end harness run."""
import numpy as np

from zupa.envs import make_env
from zupa.envs.scripted import record_demo, template_from_demo
from zupa.eval.harness import run_trial
from zupa.interfaces.constants import MAX_D_POS
from zupa.models.ditto.geometry import fit_rigid, ransac_rigid, warp
from zupa.models.ditto.policy import DittoBaseline
from zupa.models.ditto.trajectory import extract_segments


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_fit_rigid_recovers_yaw_and_translation():
    rng = np.random.default_rng(0)
    src = rng.uniform(-0.2, 0.2, (8, 3))
    r, t = _rot_z(0.4), np.array([0.05, -0.02, 0.0])
    r_hat, t_hat = fit_rigid(src, warp(src, r, t))
    assert np.allclose(r_hat, r, atol=1e-6) and np.allclose(t_hat, t, atol=1e-6)


def test_ransac_ignores_a_bad_correspondence():
    rng = np.random.default_rng(1)
    src = rng.uniform(-0.2, 0.2, (8, 3))
    r, t = _rot_z(-0.3), np.array([0.02, 0.04, 0.0])
    dst = warp(src, r, t)
    dst[3] += [0.25, -0.2, 0.0]                      # one wrong match
    r_hat, t_hat, inl = ransac_rigid(src, dst)
    assert not inl[3] and inl.sum() == 7
    assert np.allclose(r_hat, r, atol=1e-6) and np.allclose(t_hat, t, atol=1e-6)


def test_segments_found_in_a_scripted_demo():
    env = make_env("grid")
    demo = record_demo(env, "fold_towel_half", "L0", 1000)
    segs = extract_segments(demo)
    assert len(segs) >= 1
    for s in segs:
        assert s.points.shape[1] == 3 and len(s.points) >= 2


def test_config_matches_the_code_defaults():
    import yaml

    from zupa.interfaces.loaders import REPO_ROOT
    from zupa.models.ditto import geometry, policy

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "models" / "ditto.yaml").read_text())
    assert cfg["ransac_iters"] == geometry.RANSAC_ITERS
    assert cfg["inlier_tol_m"] == geometry.INLIER_TOL
    assert cfg["lift_m"] == policy.LIFT
    assert cfg["grasp_z_m"] == policy.MIN_Z
    assert cfg["yaw_only"] == DittoBaseline().yaw_only


def test_recorded_demo_carries_a_hand_track():
    env = make_env("grid")
    demo = record_demo(env, "fold_towel_half", "L0", 1000)
    assert demo.hand_pos.shape == (len(demo.frames), 3)
    assert demo.hand_grip.shape == (len(demo.frames),)
    segs = extract_segments(demo)
    assert segs and all(s.names == ("hand",) for s in segs)
    assert demo.hand_grip[0] == 0.0               # starts open


def test_hand_track_beats_the_landmark_proxy():
    env = make_env("grid")
    pid = "fold_towel_half"
    target = template_from_demo(record_demo(env, pid, "L0", 0))
    demo = record_demo(env, pid, "L0", 1000)
    with_hand = run_trial(DittoBaseline(), env, demo, pid, "L0", 0, target)
    demo.hand_pos = demo.hand_grip = None         # fall back to the proxy
    proxy = run_trial(DittoBaseline(), env, demo, pid, "L0", 0, target)
    assert with_hand.final_iou > proxy.final_iou
    assert with_hand.success and not proxy.success


def test_policy_runs_through_the_harness_within_action_limits():
    env = make_env("grid")
    pid = "fold_napkin_triangle"
    target = template_from_demo(record_demo(env, pid, "L0", 0))
    demo = record_demo(env, pid, "L0", 1000)
    policy = DittoBaseline()
    rec = run_trial(policy, env, demo, pid, "L0", 0, target, max_steps=200)
    assert rec.action_count > 0 and policy.inliers >= 3
    assert np.isfinite(rec.final_iou)
    for step in rec.steps:
        assert np.linalg.norm(step.action.d_pos) <= MAX_D_POS + 1e-9
        assert np.allclose(step.action.d_rot, 0.0)
        assert 0.0 <= step.action.gripper <= 1.0


def test_policy_is_deterministic():
    env = make_env("grid")
    pid = "fold_towel_half"
    target = template_from_demo(record_demo(env, pid, "L0", 0))
    demo = record_demo(env, pid, "L0", 1000)
    a = run_trial(DittoBaseline(), env, demo, pid, "L0", 0, target)
    b = run_trial(DittoBaseline(), env, demo, pid, "L0", 0, target)
    assert (a.final_iou, a.action_count) == (b.final_iou, b.action_count)
