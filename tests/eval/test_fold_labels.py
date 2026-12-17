"""The answer key follows the demo's fold (DITTO report 7.4): fold labels, scripts, targets."""
import numpy as np
import pytest
from envs import make_env
from envs.scripted import (
    _HALF_DOWN_AGAIN,
    FOLD_SCRIPTS,
    HUMAN_FOLD_STEPS,
    record_demo,
    script_from_labels,
    template_from_demo,
)
from eval.fold_labels import SHAKE_OUT_HEIGHT, after_shake_out, fold_labels, label
from eval.run import target_for_demo
from interfaces.loaders import REPO_ROOT, load_demo

PID = "fold_tshirt_basic"
DATA = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def env():
    e = make_env("grid")
    yield e
    e.close()


A = np.array


@pytest.mark.parametrize("ab0, ab1, moved, want", [
    ([A([-0.4, 0.3])], [A([0.0, 0.0])], 0.2, "side_in_L"),
    ([A([0.4, 0.3])], [A([0.1, 0.0])], 0.2, "side_in_R"),
    ([A([-0.3, -0.4]), A([0.3, -0.4])], [A([-0.3, 0.4]), A([0.3, 0.4])], 0.3, "half_up"),
    ([A([-0.3, 0.4]), A([0.3, 0.4])], [A([-0.3, -0.4]), A([0.3, -0.4])], 0.3, "half_down"),
    ([A([-0.4, 0.3]), A([-0.4, -0.1])], [A([0.4, 0.3]), A([0.4, -0.1])], 0.3, "sideways_LR"),
    ([A([0.4, 0.3]), A([0.4, -0.1])], [A([-0.4, 0.3]), A([-0.4, -0.1])], 0.3, "sideways_RL"),
    ([A([0.0, 0.0])], [A([0.0, 0.0])], 0.01, "tiny"),
    ([A([2.0, 0.0])], [A([0.0, 0.0])], 0.3, "off_shirt"),
])
def test_label_rules(ab0, ab1, moved, want):
    assert label(ab0, ab1, moved) == want


def test_shake_out_is_the_last_high_grasp():
    pos = np.zeros((10, 2, 3))
    grip = np.zeros((10, 2))
    grip[1:4, 0] = 1
    pos[2, 0, 2] = SHAKE_OUT_HEIGHT + 0.1     # lifted: the shake-out, released at sample 4
    grip[6:8, 1] = 1                          # a low grasp later: a fold, kept
    assert after_shake_out(pos, grip) == 4


def test_script_from_labels():
    assert script_from_labels(["side_in_L", "side_in_R", "half_down"]) == FOLD_SCRIPTS[PID]
    assert script_from_labels(["half_up", "half_down"]) == HUMAN_FOLD_STEPS["half_up"] + _HALF_DOWN_AGAIN
    with pytest.raises(ValueError):
        script_from_labels([])
    with pytest.raises(ValueError):
        script_from_labels(["tiny"])


def test_simulator_demo_key_is_unchanged(env):
    """A simulator demo shows the procedure's own script, so its answer key is exactly the old one."""
    demo = record_demo(env, PID, "L0", seed=1000)
    assert fold_labels(demo) == ["side_in_L", "side_in_R", "half_down"]
    old = template_from_demo(record_demo(env, PID, "L0", 0))
    new = target_for_demo(env, demo, PID, "L0", 0)
    assert np.array_equal(old.mask, new.mask)
    assert all(np.allclose(old.landmarks[n], new.landmarks[n]) for n in old.landmarks)


@pytest.mark.skipif(not (DATA / "warehouse-annotations-v3").exists(), reason="needs human-hands-v3 data")
def test_human_demo_key_follows_its_fold(env):
    """Take 0033 folds sleeves in, hem up, then sideways; its key is that fold, not the script's."""
    demo = load_demo(PID, episode_id="ep_flatnfold_0033", prod_dir=DATA / "warehouse/releases/prod-v1",
                     annotations_dir=DATA / "warehouse-annotations-v3", frame="sim")
    assert fold_labels(demo) == ["side_in_L", "side_in_R", "half_up", "sideways_LR"]
    obs = env.reset(procedure_id=PID, level="L0", seed=0)
    collar = obs.landmarks["collar"].uv.astype(float)
    hem = (obs.landmarks["hem_L"].uv.astype(float) + obs.landmarks["hem_R"].uv.astype(float)) / 2

    def along(mask):            # 0 = collar end, 1 = hem end of the flat shirt
        rows, cols = np.nonzero(mask)
        d = hem - collar
        return float(np.mean(((np.c_[cols, rows] - collar) @ d) / (d @ d)))

    old = template_from_demo(record_demo(env, PID, "L0", 0))
    new = target_for_demo(env, demo, PID, "L0", 0)
    assert along(old.mask) > 0.7      # the script's fold: hem end
    assert along(new.mask) < 0.5      # the demo's hem-up fold: collar half
