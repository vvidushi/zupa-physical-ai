"""Phase 1.3: the garment env honours the data contract and drives the harness."""
import numpy as np
import pytest
from envs import GRIPPER_HOME, ClothEnv, bimanual, garment_for_procedure, hands
from envs.scripted import FOLD_SCRIPTS, PickPlacePolicy, RandomPolicy
from eval.harness import run_trial
from eval.metrics import FoldTemplate, mask_iou
from interfaces.constants import CAMERA_IDS, IMAGE_HW, LANDMARK_NAMES, MAX_D_POS
from interfaces.loaders import dev_procedures
from interfaces.schema import Action, Demo, Perturbation, TrialRecord


def _demo(pid):
    return Demo(procedure_id=pid, take=0, frames=[], source="softgym")


def _hold(gripper=0.0, d_pos=(0, 0, 0), hand=0):
    """Move one hand (0 = left, 1 = right); the other stays still and open."""
    dp, g = np.zeros((2, 3)), np.zeros(2)
    dp[hand], g[hand] = d_pos, gripper
    return bimanual(dp, g)


def _walk_to(env, targets, gripper):
    """Drive both hands onto (2, 3) targets at the step limit."""
    pos = env.sim.grippers()
    while np.linalg.norm(targets - pos, axis=1).max() > 1e-6:
        step = targets - pos
        n = np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
        step = step * np.minimum(1.0, MAX_D_POS / n)
        pos = pos + step
        env.step(bimanual(step, gripper))


def test_every_dev_procedure_has_a_garment_and_a_script():
    for pid in dev_procedures():
        garment_for_procedure(pid)
        assert pid in FOLD_SCRIPTS


def test_obs_matches_the_contract():
    obs = ClothEnv().reset("fold_tshirt_basic", "L0", 0)
    h, w = IMAGE_HW
    assert set(obs.rgb) == set(obs.depth) == set(obs.cam_K) == set(obs.cam_T) == set(CAMERA_IDS)
    for cid in CAMERA_IDS:
        assert obs.rgb[cid].shape == (h, w, 3) and obs.rgb[cid].dtype == np.uint8
        assert obs.depth[cid].shape == (h, w) and obs.depth[cid].dtype == np.float32
        assert obs.cam_K[cid].shape == (3, 3) and obs.cam_T[cid].shape == (4, 4)
    assert obs.garment_mask.shape == (h, w) and obs.garment_mask.dtype == np.uint8
    assert obs.garment_mask.sum() > 0
    assert set(obs.landmarks) <= set(LANDMARK_NAMES)
    for lm in obs.landmarks.values():
        assert lm.xyz.shape == (3,) and lm.uv.shape == (2,)
        assert lm.visible            # a flat garment hides nothing
    assert obs.t == 0.0


def test_landmark_uv_lands_on_the_mask():
    obs = ClothEnv().reset("fold_towel_half", "L0", 0)
    for lm in obs.landmarks.values():
        u, v = np.clip(np.round(lm.uv).astype(int), 0, [IMAGE_HW[1] - 1, IMAGE_HW[0] - 1])
        patch = obs.garment_mask[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
        assert patch.any()


def test_matched_trials_reproduce_the_scene():
    a = ClothEnv().reset("fold_towel_half", "L2", 7)
    b = ClothEnv().reset("fold_towel_half", "L2", 7)
    c = ClothEnv().reset("fold_towel_half", "L2", 8)
    assert np.array_equal(a.garment_mask, b.garment_mask)
    assert np.array_equal(a.rgb["cam_front"], b.rgb["cam_front"])
    assert not np.array_equal(a.garment_mask, c.garment_mask)


def test_step_clips_translation_and_keeps_the_idle_hand_in_place():
    env = ClothEnv()
    env.reset("fold_towel_half", "L0", 0)
    assert env.sim.grippers().shape == (2, 3)
    assert np.allclose(env.sim.grippers(), GRIPPER_HOME)
    obs = env.step(_hold(d_pos=(1.0, 0, 0), hand=0))
    moved = np.linalg.norm(env.sim.grippers() - GRIPPER_HOME, axis=1)
    assert np.isclose(moved[0], MAX_D_POS) and moved[1] == 0.0
    assert obs.t > 0


def test_grasp_lifts_the_corner_and_release_drops_it():
    env = ClothEnv()
    obs = env.reset("fold_towel_half", "L0", 0)
    corner = obs.landmarks["corner_TL"].xyz
    _walk_to(env, np.stack([corner, GRIPPER_HOME[1]]), [0.0, 0.0])   # left hand onto the corner
    env.step(_hold(1.0))
    assert len(env.sim.held(0)) > 0 and len(env.sim.held(1)) == 0
    for _ in range(3):
        obs = env.step(_hold(1.0, (0, 0, MAX_D_POS)))
    assert obs.landmarks["corner_TL"].xyz[2] > 0.1
    env.step(_hold(0.0))
    for _ in range(10):
        obs = env.step(_hold(0.0))
    assert obs.landmarks["corner_TL"].xyz[2] < 0.02


def test_two_hands_lift_both_top_corners_together():
    env = ClothEnv()
    obs = env.reset("fold_towel_half", "L0", 0)
    corners = np.stack([obs.landmarks["corner_TL"].xyz, obs.landmarks["corner_TR"].xyz])
    _walk_to(env, corners, [0.0, 0.0])
    env.step(bimanual(np.zeros((2, 3)), np.ones(2)))
    assert len(env.sim.held(0)) > 0 and len(env.sim.held(1)) > 0
    assert not set(env.sim.held(0)) & set(env.sim.held(1))
    _walk_to(env, corners + [0, 0, 0.15], [1.0, 1.0])
    obs = env.step(bimanual(np.zeros((2, 3)), np.ones(2)))
    assert obs.landmarks["corner_TL"].xyz[2] > 0.1 and obs.landmarks["corner_TR"].xyz[2] > 0.1


def test_scripted_towel_fold_lands_both_corners():
    env = ClothEnv()
    obs = env.reset("fold_towel_half", "L0", 0)
    policy = PickPlacePolicy()
    policy.reset(_demo("fold_towel_half"))
    while (action := policy.act(obs)) is not None:
        obs = env.step(action)
    lm = {n: landmark.xyz for n, landmark in obs.landmarks.items()}
    assert np.linalg.norm(lm["corner_TL"] - lm["corner_BL"]) < 0.03
    assert np.linalg.norm(lm["corner_TR"] - lm["corner_BR"]) < 0.03


def test_scripted_towel_fold_halves_the_footprint_and_hides_a_layer():
    env = ClothEnv()
    obs = env.reset("fold_towel_half", "L0", 0)
    area0 = obs.garment_mask.sum()
    policy = PickPlacePolicy()
    policy.reset(_demo("fold_towel_half"))
    for _ in range(200):
        action = policy.act(obs)
        if action is None:
            break
        obs = env.step(action)
    else:
        pytest.fail("scripted fold did not finish")
    assert 0.4 < obs.garment_mask.sum() / area0 < 0.7
    assert not all(lm.visible for lm in obs.landmarks.values())


@pytest.mark.parametrize("kind", [
    "grasp_slip", "cloth_displacement", "partial_fold_reversal",
    "fabric_bunching", "landmark_occlusion",
])
def test_every_perturbation_applies(kind):
    env = ClothEnv()
    before = env.reset("fold_towel_half", "L1", 0)
    after = env.inject(Perturbation(kind=kind, at_step=0))
    assert np.isfinite(env.sim.positions()).all()
    if kind == "cloth_displacement":
        assert not np.array_equal(before.garment_mask, after.garment_mask)
    if kind == "landmark_occlusion":
        assert not all(lm.visible for lm in after.landmarks.values())


def test_occlusion_hides_a_landmark_without_moving_the_cloth():
    env = ClothEnv()
    env.reset("fold_towel_half", "L1", 0)
    x = env.sim.positions().copy()
    env.inject(Perturbation(kind="landmark_occlusion", at_step=0))
    assert np.array_equal(env.sim.positions(), x)
    assert not np.any(env.last_shift)


def test_displacement_moves_the_target_with_the_cloth():
    from eval.metrics import max_landmark_error, shift_template
    env = ClothEnv()
    flat = env.reset("fold_towel_half", "L0", 0)
    target = FoldTemplate(procedure_id="fold_towel_half", mask=flat.garment_mask,
                          landmarks={n: lm.xyz.copy() for n, lm in flat.landmarks.items()})
    pushed = env.inject(Perturbation(kind="cloth_displacement", at_step=0))
    assert np.linalg.norm(env.last_shift) == pytest.approx(0.05)
    moved = shift_template(target, env.last_shift, pushed)
    # Nothing was folded, so against the moved target the pushed cloth is (nearly) a perfect match.
    assert mask_iou(pushed.garment_mask, moved.mask) > 0.95 > mask_iou(pushed.garment_mask, target.mask)
    assert max_landmark_error(pushed, moved) < 0.01 < max_landmark_error(pushed, target)


def test_scripted_fold_survives_a_push_through_the_harness():
    from envs.scripted import record_demo, template_from_demo
    pid = "fold_napkin_triangle"
    template = template_from_demo(record_demo(ClothEnv(), pid, "L0", seed=0))
    rec = run_trial(PickPlacePolicy(), ClothEnv(), _demo(pid), pid, "L0", 0, template,
                    perturbation=Perturbation(kind="cloth_displacement", at_step=0))
    assert rec.success


@pytest.mark.parametrize("policy", [PickPlacePolicy(), RandomPolicy(seed=0, max_steps=20)])
def test_harness_runs_a_trial_on_the_env(policy):
    pid = "fold_napkin_triangle"
    flat = ClothEnv().reset(pid, "L0", 0)
    template = FoldTemplate(
        procedure_id=pid, mask=flat.garment_mask,
        landmarks={n: lm.xyz for n, lm in flat.landmarks.items()},
    )
    rec = run_trial(policy, ClothEnv(), _demo(pid), pid, "L0", 0, template,
                    perturbation=Perturbation(kind="grasp_slip", at_step=5))
    assert isinstance(rec, TrialRecord)
    assert rec.action_count == len(rec.steps) > 0
    assert rec.success is not None and rec.final_iou is not None


def test_make_env_is_the_single_entry_point():
    from envs import make_env
    assert isinstance(make_env(), ClothEnv)
    with pytest.raises(ValueError):
        make_env("mujoco")


@pytest.mark.parametrize("bad", [
    Action(d_pos=np.zeros(2), d_rot=np.zeros(3), gripper=0.0),
    Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=0.0, right_d_pos=np.zeros(2)),
    Action(d_pos=np.array([np.nan, 0, 0]), d_rot=np.zeros(3), gripper=0.0),
    Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=0.0, right_d_pos=np.array([0, np.inf, 0])),
    Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=1.5),
    Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=0.0, right_gripper=-0.5),
])
def test_step_rejects_malformed_actions(bad):
    env = ClothEnv()
    env.reset("fold_towel_half", "L0", 0)
    with pytest.raises(ValueError):
        env.step(bad)
    with pytest.raises(TypeError):
        env.step((np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(2)))


def test_bimanual_and_hands_round_trip_left_then_right():
    d_pos = np.array([[1, 2, 3], [7, 8, 9]], float)
    d_rot = np.array([[4, 5, 6], [10, 11, 12]], float)
    a = bimanual(d_pos, [0.0, 1.0], d_rot)
    assert list(a.d_pos) == [1, 2, 3] and list(a.right_d_pos) == [7, 8, 9]
    assert a.gripper == 0.0 and a.right_gripper == 1.0
    p, r, g = hands(a)
    assert np.array_equal(p, d_pos) and np.array_equal(r, d_rot) and list(g) == [0.0, 1.0]


def test_a_one_hand_action_leaves_the_right_hand_idle():
    env = ClothEnv()
    env.reset("fold_towel_half", "L0", 0)
    env.step(Action(d_pos=np.array([1.0, 0, 0]), d_rot=np.zeros(3), gripper=0.0))
    moved = np.linalg.norm(env.sim.grippers() - GRIPPER_HOME, axis=1)
    assert np.isclose(moved[0], MAX_D_POS) and moved[1] == 0.0


def test_scripted_replay_of_a_recorded_demo_succeeds_through_the_harness():
    from envs.scripted import record_demo, template_from_demo
    from interfaces.constants import DEMO_FRAMES
    pid = "fold_napkin_triangle"
    demo = record_demo(ClothEnv(), pid, "L1", seed=3)
    assert len(demo.frames) == DEMO_FRAMES
    template = template_from_demo(demo)
    rec = run_trial(PickPlacePolicy(), ClothEnv(), demo, pid, "L1", 3, template)
    assert rec.final_iou == pytest.approx(1.0)
    assert rec.landmark_error == pytest.approx(0.0, abs=1e-6)
    assert rec.success


def test_a_target_with_every_landmark_hidden_is_judged_by_shape():
    from envs.scripted import record_demo, template_from_demo
    from eval.metrics import success
    pid = "fold_towel_quarters"
    demo = record_demo(ClothEnv(), pid, "L0", seed=0)
    template = template_from_demo(demo)
    assert not any(template.visible.values())           # two hands stack all four corners
    assert success(demo.frames[-1], template)            # the fold itself passes
    assert not success(demo.frames[0], template)         # the flat towel does not


# --- Demo hand tracks (for trajectory-transfer models such as DITTO) ---------

def test_demo_records_both_hands_at_every_step():
    from envs import make_env
    from envs.scripted import record_demo
    from interfaces.constants import DEMO_FRAMES

    env = make_env("grid")
    demo = record_demo(env, "fold_towel_half", "L0", 0)
    assert set(demo.hands) == {"left", "right"}
    left, right = demo.hands["left"], demo.hands["right"]
    assert len(left.t) == len(right.t) > DEMO_FRAMES          # every step, not just the frames
    assert np.all(np.diff(left.t) > 0)
    assert {round(f.t, 6) for f in demo.frames} <= {round(x, 6) for x in left.t}
    for track in (left, right):                               # each hand grabbed and let go
        assert track.gripper.max() >= 0.5 and track.gripper[-1] < 0.5
        assert np.ptp(track.pos, axis=0).max() > 0.05         # and actually travelled


def test_replaying_only_the_hand_tracks_reproduces_the_fold():
    """What DITTO does: copy each hand's path and grip timing, ignoring the frames."""
    from envs import make_env
    from envs.scripted import record_demo, template_from_demo

    class ReplayHands:
        name = "replay_hands"

        def reset(self, demo):
            left, right = demo.hands["left"], demo.hands["right"]
            self._pos = np.stack([left.pos, right.pos], axis=1)          # (T, 2, 3)
            self._grip = np.stack([left.gripper, right.gripper], axis=1)  # (T, 2)
            self._k = 0

        def act(self, obs):
            if self._k + 1 >= len(self._pos):
                return None
            k, self._k = self._k, self._k + 1
            return bimanual(self._pos[k + 1] - self._pos[k], self._grip[k + 1])

    env = make_env("grid")
    for pid in ("fold_towel_half", "fold_tshirt_basic"):
        demo = record_demo(env, pid, "L0", 0)
        rec = run_trial(ReplayHands(), env, demo, pid, "L0", 0, template_from_demo(demo))
        assert rec.success, (pid, rec.final_iou, rec.landmark_error)


def test_hand_tracks_are_optional_and_checked():
    from interfaces.schema import Demo, HandTrack

    assert Demo(procedure_id="fold_towel_half", take=0, frames=[], source="vrfolding").hands is None
    with pytest.raises(ValueError):
        HandTrack(t=np.array([0.0, 0.1]), pos=np.zeros((3, 3)), rot=np.zeros((2, 3)),
                  gripper=np.zeros(2))
    with pytest.raises(ValueError):
        HandTrack(t=np.array([0.1, 0.0]), pos=np.zeros((2, 3)), rot=np.zeros((2, 3)),
                  gripper=np.zeros(2))
