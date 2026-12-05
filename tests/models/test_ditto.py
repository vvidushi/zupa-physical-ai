"""DITTO baseline: align the demo shirt to the live shirt, then replay the two-hand path."""
import numpy as np
import pytest
from ditto_baseline.geometry import warp
from ditto_baseline.policy import DittoBaseline, make_policy
from envs import make_env
from envs.cloth_env import hands
from envs.scripted import PickPlacePolicy, record_demo, template_from_demo
from eval.harness import run_trial
from interfaces.constants import MAX_D_POS
from interfaces.schema import Demo

PID = "fold_tshirt_basic"     # uses both hands: sleeves one at a time, then the body with two


@pytest.fixture(scope="module")
def env():
    e = make_env("grid")
    yield e
    e.close()


def test_reset_needs_hand_tracks():
    with pytest.raises(ValueError, match="Demo.hands"):
        DittoBaseline().reset(Demo(procedure_id=PID, take=0, frames=[], source="softgym"))


def test_factory_returns_ditto():
    assert make_policy(3).name == "ditto"


def test_same_scene_replay_reproduces_the_demo(env):
    """Demo and test scene identical: DITTO must send the demonstrator's own actions and fold.

    IoU is not exactly 1: the harness passes actions as float32, and the cloth amplifies
    that rounding (the scripted fold replayed through the harness lands at the same IoU).
    """
    demo = record_demo(env, PID, "L0", seed=0)
    target = template_from_demo(demo)
    ditto = run_trial(make_policy(0), env, demo, PID, "L0", 0, target)
    scripted = run_trial(PickPlacePolicy(), env, demo, PID, "L0", 0, target)
    assert ditto.success
    assert ditto.action_count == scripted.action_count
    for a, b in zip(ditto.steps, scripted.steps):
        (pa, _, ga), (pb, _, gb) = hands(a.action), hands(b.action)
        np.testing.assert_allclose(pa, pb, atol=1e-6)
        np.testing.assert_array_equal(ga, gb)


def test_actions_use_both_hands_within_limits(env):
    demo = record_demo(env, PID, "L0", seed=1000)
    pol = make_policy(0)
    obs = env.reset(procedure_id=PID, level="L0", seed=0)
    pol.reset(demo)
    moved = np.zeros(2, dtype=bool)
    closed = np.zeros(2, dtype=bool)
    for _ in range(400):
        a = pol.act(obs)
        if a is None:
            break
        d_pos, _, g = hands(a)
        assert (np.linalg.norm(d_pos, axis=1) <= MAX_D_POS + 1e-9).all()
        moved |= np.linalg.norm(d_pos, axis=1) > 0
        closed |= g >= 0.5
        obs = env.step(a)
    else:
        pytest.fail("DITTO never finished")
    assert moved.all() and closed.all(), "both hands should move and grasp in a t-shirt fold"


def test_alignment_maps_demo_shirt_onto_live_shirt(env):
    """L1 moves the shirt up to 5 cm and turns it up to 20 degrees; the fit must undo that."""
    demo = record_demo(env, PID, "L1", seed=1000)
    obs = env.reset(procedure_id=PID, level="L1", seed=0)
    pol = make_policy(0)
    pol.reset(demo)
    pol.act(obs)                          # the first act aligns and plans
    r, t = pol.alignment
    src = demo.frames[0].landmarks
    names = [n for n, lm in obs.landmarks.items() if lm.visible and src[n].visible]
    before = [np.linalg.norm(src[n].xyz[:2] - obs.landmarks[n].xyz[:2]) for n in names]
    after = [np.linalg.norm(warp(src[n].xyz, r, t)[:2] - obs.landmarks[n].xyz[:2]) for n in names]
    assert pol.inliers >= 3
    assert np.median(after) < 0.01 < np.median(before)


def test_no_align_replays_the_recorded_path(env):
    demo = record_demo(env, PID, "L1", seed=1000)
    obs = env.reset(procedure_id=PID, level="L1", seed=0)
    pol = DittoBaseline(align=False)
    pol.reset(demo)
    pol.act(obs)
    r, t = pol.alignment
    np.testing.assert_array_equal(r, np.eye(3))
    np.testing.assert_array_equal(t, np.zeros(3))


def test_scale_fit_recovers_size_turn_and_shift():
    """Made-up points with a known answer: 12% smaller, turned 15 degrees, shifted."""
    from ditto_baseline.geometry import plane_scale, ransac_rigid

    rng = np.random.default_rng(0)
    src = np.c_[rng.uniform(-0.3, 0.3, (10, 2)), np.full(10, 0.01)]
    a = np.deg2rad(15)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    k = 0.88
    dst = src @ (np.diag([k, k, 1.0]) @ rot).T + [0.04, -0.02, 0.0]
    r, t, _ = ransac_rigid(src, dst, yaw_only=True, with_scale=True)
    assert plane_scale(r) == pytest.approx(k, abs=1e-9)
    np.testing.assert_allclose(warp(src, r, t), dst, atol=1e-9)
    r0, _, _ = ransac_rigid(src, dst, yaw_only=True)
    assert plane_scale(r0) == pytest.approx(1.0)          # the paper's fit never changes size


def test_scale_version_fits_garment_better_on_l2(env):
    """L2 changes the shirt's size; the extra version should match the live shirt more closely."""
    from ditto_baseline.policy import make_policy_scale

    demo = record_demo(env, PID, "L2", seed=1000)
    obs = env.reset(procedure_id=PID, level="L2", seed=0)
    src = demo.frames[0].landmarks
    names = [n for n, lm in obs.landmarks.items() if lm.visible and src[n].visible]

    def residual(pol):
        pol.reset(demo)
        pol.act(obs)
        r, t = pol.alignment
        return np.median([np.linalg.norm(warp(src[n].xyz, r, t)[:2] - obs.landmarks[n].xyz[:2])
                          for n in names])

    rigid, scaled = make_policy(0), make_policy_scale(0)
    assert residual(scaled) < residual(rigid)
    assert scaled.size_factor != pytest.approx(1.0, abs=1e-3)
    assert rigid.size_factor == pytest.approx(1.0)


def _human_like_demo(n: int = 800, seed: int = 0) -> Demo:
    """A long, wiggly two-hand track like a human demo in the simulator frame: grasps
    3-6 cm above the table, four grasp/release pairs per hand, about n samples."""
    from interfaces.schema import HandTrack

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 20.0, n)
    hands_ = {}
    for k, (hand, x0) in enumerate((("left", -0.12), ("right", 0.12))):
        pos = np.c_[x0 + 0.1 * np.sin(t / 2 + k), 0.1 * np.cos(t / 3 + k), 0.06 + 0.04 * np.sin(t)]
        pos += rng.normal(scale=0.002, size=pos.shape)
        grip = ((t // 2.5) % 2 == 1).astype(np.float32)          # closed on every other 2.5 s
        hands_[hand] = HandTrack(t=t, pos=pos, rot=np.zeros((n, 3)), gripper=grip)
    return Demo(procedure_id=PID, take=0, frames=[], source="flatnfold", hands=hands_)


def _replay(pol: DittoBaseline, demo: Demo):
    """Every action of the replay and the dead-reckoned hand positions after it."""
    from envs.cloth_env import GRIPPER_HOME

    pol.reset(demo)
    ee, out = GRIPPER_HOME.copy(), []
    while (a := pol.act(None)) is not None:
        d_pos, _, grips = hands(a)
        out.append((ee.copy(), d_pos, grips))
        ee = ee + d_pos
    return out


def test_long_human_path_is_thinned_to_fit_and_keeps_every_grip_change():
    demo = _human_like_demo()
    pol = DittoBaseline(align=False)
    acts = _replay(pol, demo)
    assert len(acts) <= 200 and len(acts) == pol.planned_actions
    assert pol.points_total == 799 and pol.points_kept < pol.points_total and pol.thin_tol > 0
    for h, hand in enumerate(("left", "right")):
        demo_changes = int((np.diff(demo.hands[hand].gripper >= 0.5) != 0).sum())
        grips = np.array([g[h] for _, _, g in acts]) >= 0.5
        assert int((np.diff(np.r_[False, grips]) != 0).sum()) == demo_changes


def test_grips_change_on_the_spot_and_grasps_land_on_the_cloth():
    from ditto_baseline.policy import GRASP_HEIGHT

    acts = _replay(DittoBaseline(align=False), _human_like_demo())
    prev = np.zeros(2, dtype=bool)
    n_grasps = 0
    for ee, d_pos, grips in acts:
        now = grips >= 0.5
        if not np.array_equal(now, prev):
            np.testing.assert_allclose(d_pos, 0.0, atol=1e-9)      # the simulator grips before it moves
            for h in np.flatnonzero(now & ~prev):
                assert ee[h, 2] <= GRASP_HEIGHT + 1e-6             # within reach of cloth on the table
                n_grasps += 1
        assert (ee[:, 2] >= -1e-9).all()                           # never below the table
        prev = now
    assert n_grasps == 8


def test_human_shake_out_is_skipped():
    """A take that first lifts the shirt high (the shake-out) replays only what comes after it."""
    from ditto_baseline.policy import SHAKE_OUT_HEIGHT

    demo = _human_like_demo(n=400)
    for h in demo.hands.values():
        h.gripper[:40] = 1.0                        # grasp ...
        h.pos[:40, 2] = np.linspace(0.05, 0.6, 40)  # ... lifted 60 cm: the shake-out
        h.gripper[40:60] = 0.0                      # released at sample 40
    pol = DittoBaseline(align=False)
    acts = _replay(pol, demo)
    assert pol.points_skipped == 40
    assert max(ee[:, 2].max() for ee, _, _ in acts) < SHAKE_OUT_HEIGHT


def test_affine_fit_recovers_separate_stretch_and_keeps_heights():
    from ditto_baseline.geometry import fit_affine_plane, plane_scale

    rng = np.random.default_rng(3)
    src = np.c_[rng.uniform(-0.3, 0.3, (8, 2)), rng.uniform(0.0, 0.02, 8)]
    a = np.array([[0.6, -0.2], [0.3, 1.1]])                     # different stretch per direction, turned
    dst = src.copy()
    dst[:, :2] = src[:, :2] @ a.T + [0.05, -0.1]
    r, t = fit_affine_plane(src, dst)
    np.testing.assert_allclose(r[:2, :2], a, atol=1e-9)
    np.testing.assert_allclose(warp(src, r, t), dst, atol=1e-9)
    assert r[2, 2] == 1.0 and t[2] == 0.0
    assert plane_scale(r) == pytest.approx(np.sqrt(np.linalg.det(a)))


def test_affine_version_fits_a_differently_shaped_demo_shirt(env):
    """A demo shirt 1.4x wider and 0.8x as long: only the affine extra lines it up."""
    from ditto_baseline.policy import make_policy_affine

    demo = record_demo(env, PID, "L0", seed=1000)
    for lm in demo.frames[0].landmarks.values():
        lm.xyz[:2] *= [1.4, 0.8]
    obs = env.reset(procedure_id=PID, level="L0", seed=0)
    src = demo.frames[0].landmarks
    names = [n for n, lm in obs.landmarks.items() if lm.visible and src[n].visible]

    def residual(pol):
        pol.reset(demo)
        pol.act(obs)
        r, t = pol.alignment
        return np.median([np.linalg.norm(warp(src[n].xyz, r, t)[:2] - obs.landmarks[n].xyz[:2]) for n in names])

    assert make_policy_affine(0).name == "ditto_affine"
    assert residual(make_policy_affine(0)) < 0.01 < residual(make_policy(0))


def test_simulator_demos_are_never_cut(env):
    """The simulator's pants fold lifts higher than a shake-out; only Flat'n'Fold takes are cut."""
    from ditto_baseline.policy import SHAKE_OUT_HEIGHT

    demo = record_demo(env, "fold_pants_half", "L0", seed=1000)
    assert max(h.pos[:, 2].max() for h in demo.hands.values()) > SHAKE_OUT_HEIGHT
    pol = make_policy(0)
    pol.reset(demo)
    pol.act(env.reset(procedure_id="fold_pants_half", level="L0", seed=0))
    assert pol.points_skipped == 0
    assert pol.points_kept == len(demo.hands["left"].t) - 1
