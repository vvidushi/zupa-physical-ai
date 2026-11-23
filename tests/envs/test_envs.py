"""Phase 1.3: the garment env honours the data contract and drives the harness."""
import numpy as np
import pytest

from zupa.envs import GRIPPER_HOME, ClothEnv, garment_for_procedure
from zupa.envs.scripted import FOLD_SCRIPTS, PickPlacePolicy, RandomPolicy
from zupa.eval.harness import run_trial
from zupa.eval.metrics import FoldTemplate
from zupa.interfaces.constants import CAMERA_IDS, IMAGE_HW, LANDMARK_NAMES, MAX_D_POS
from zupa.interfaces.loaders import dev_procedures
from zupa.interfaces.schema import Action, Demo, Perturbation, TrialRecord


def _demo(pid):
    return Demo(procedure_id=pid, take=0, frames=[], source="softgym")


def _hold(gripper=0.0, d_pos=(0, 0, 0)):
    return Action(d_pos=np.asarray(d_pos, float), d_rot=np.zeros(3), gripper=gripper)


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


def test_step_clips_translation_and_keeps_the_gripper_in_place_when_idle():
    env = ClothEnv()
    env.reset("fold_towel_half", "L0", 0)
    assert np.allclose(env.sim.gripper(), GRIPPER_HOME)
    obs = env.step(_hold(d_pos=(1.0, 0, 0)))
    assert np.isclose(np.linalg.norm(env.sim.gripper() - GRIPPER_HOME), MAX_D_POS)
    assert obs.t > 0


def test_grasp_lifts_the_corner_and_release_drops_it():
    env = ClothEnv()
    obs = env.reset("fold_towel_half", "L0", 0)
    corner = obs.landmarks["corner_TL"].xyz
    pos = GRIPPER_HOME.copy()
    while np.linalg.norm(corner - pos) > 1e-6:          # walk the gripper onto the corner
        step = corner - pos
        step = step * min(1.0, MAX_D_POS / np.linalg.norm(step))
        pos = pos + step
        env.step(_hold(0.0, step))
    env.step(_hold(1.0))
    assert len(env.sim.held()) > 0
    for _ in range(3):
        obs = env.step(_hold(1.0, (0, 0, MAX_D_POS)))
    assert obs.landmarks["corner_TL"].xyz[2] > 0.1
    env.step(_hold(0.0))
    for _ in range(10):
        obs = env.step(_hold(0.0))
    assert obs.landmarks["corner_TL"].xyz[2] < 0.02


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
    from zupa.envs import make_env
    assert isinstance(make_env(), ClothEnv)
    with pytest.raises(ValueError):
        make_env("mujoco")


@pytest.mark.parametrize("bad", [
    Action(d_pos=np.zeros(2), d_rot=np.zeros(3), gripper=0.0),
    Action(d_pos=np.array([np.nan, 0, 0]), d_rot=np.zeros(3), gripper=0.0),
    Action(d_pos=np.zeros(3), d_rot=np.zeros(3), gripper=1.5),
])
def test_step_rejects_malformed_actions(bad):
    env = ClothEnv()
    env.reset("fold_towel_half", "L0", 0)
    with pytest.raises(ValueError):
        env.step(bad)
    with pytest.raises(TypeError):
        env.step((np.zeros(3), np.zeros(3), 0.0))


def test_scripted_replay_of_a_recorded_demo_succeeds_through_the_harness():
    from zupa.envs.scripted import record_demo, template_from_demo
    from zupa.interfaces.constants import DEMO_FRAMES
    pid = "fold_napkin_triangle"
    demo = record_demo(ClothEnv(), pid, "L1", seed=3)
    assert len(demo.frames) == DEMO_FRAMES
    template = template_from_demo(demo)
    rec = run_trial(PickPlacePolicy(), ClothEnv(), demo, pid, "L1", 3, template)
    assert rec.final_iou == pytest.approx(1.0)
    assert rec.landmark_error == pytest.approx(0.0, abs=1e-9)
    assert rec.success
