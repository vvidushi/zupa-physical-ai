"""Model 3 end-to-end: emitter -> DSL plan -> grounded action rollout."""
import numpy as np
import pytest

from zupa.interfaces.constants import MAX_D_POS
from zupa.interfaces.schema import Demo, Landmark, Obs
from zupa.models.m3_hier.dsl import DSLProgram, Fold, Grasp, Release
from zupa.models.m3_hier.emitter import ScriptedSubgoalEmitter, VLMSubgoalEmitter
from zupa.models.m3_hier.policy import HierarchicalDSLPolicy

TL = np.array([0.10, 0.0, 0.0])
BR = np.array([0.0, 0.10, 0.0])


def _landmark(xyz, visible=True):
    return Landmark(xyz=np.asarray(xyz, float), uv=np.zeros(2), visible=visible)


def _obs():
    lms = {
        "corner_TL": _landmark(TL),
        "corner_BR": _landmark(BR),
        "centerline": _landmark([0.05, 0.05, 0.0]),
    }
    return Obs(
        rgb={"cam_front": np.zeros((2, 2, 3), np.uint8)},
        depth={"cam_front": np.zeros((2, 2), np.float32)},
        cam_K={"cam_front": np.eye(3)},
        cam_T={"cam_front": np.eye(4)},
        garment_mask=np.zeros((2, 2), np.uint8),
        landmarks=lms,
        t=0.0,
    )


def _demo(pid="fold_tl_br"):
    return Demo(procedure_id=pid, take=0, frames=[], source="folddemo60")


def _program():
    return DSLProgram((
        Grasp(landmark="corner_TL", hand="L"),
        Fold(src="corner_TL", dst="corner_BR"),
        Release(hand="L"),
    ))


def _policy():
    emitter = ScriptedSubgoalEmitter({"fold_tl_br": _program()})
    return HierarchicalDSLPolicy(emitter, reach_tol=0.02)


def test_reset_emits_the_plan_without_training():
    p = _policy()
    p.reset(_demo())
    assert p.plan == _program().operations


def test_rollout_terminates_and_respects_action_limits():
    p = _policy()
    p.reset(_demo())
    obs = _obs()
    actions = []
    for _ in range(200):  # generous bound; must finish well before this
        a = p.act(obs)
        if a is None:
            break
        actions.append(a)
    else:
        pytest.fail("policy did not terminate")

    assert actions, "expected at least one action"
    for a in actions:
        assert np.linalg.norm(a.d_pos) <= MAX_D_POS + 1e-9
        assert np.allclose(a.d_rot, 0.0)  # position-only prototype
        assert 0.0 <= a.gripper <= 1.0


def test_gripper_closes_on_grasp_then_opens_on_release():
    p = _policy()
    p.reset(_demo())
    obs = _obs()
    grips = []
    while (a := p.act(obs)) is not None:
        grips.append(a.gripper)
    assert 1.0 in grips           # closed to grasp/hold
    assert grips[-1] == 0.0       # released at the end


def test_end_effector_reaches_the_fold_target():
    p = _policy()
    p.reset(_demo())
    obs = _obs()
    while p.act(obs) is not None:
        pass
    # After grasp(TL) -> fold(->BR), the commanded EE should be at BR.
    assert np.linalg.norm(p._ee_pos - BR) <= p.reach_tol


def test_vlm_emitter_is_honest_stub():
    with pytest.raises(NotImplementedError):
        VLMSubgoalEmitter().emit(_demo())


def test_scripted_emitter_rejects_unknown_procedure():
    p = _policy()
    with pytest.raises(KeyError):
        p.reset(_demo("unseen_procedure"))
