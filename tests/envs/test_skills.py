"""The skill library: four primitives, with pull/align/regrasp as compositions."""
import numpy as np

from zupa.interfaces.constants import FOLD_LINE_PREFIX, MAX_D_POS
from zupa.interfaces.schema import Landmark, Obs
from zupa.models.m3_hier.dsl import Fold, Grasp, Release, Smooth
from zupa.models.m3_hier.grounding import skill_for
from zupa.skills import (
    COMPOSITIONS,
    PRIMITIVES,
    FoldSkill,
    GraspSkill,
    ReleaseSkill,
    SmoothSkill,
    clip_step,
    resolve_point,
    visible_centroid,
)


def _lm(xyz, visible=True):
    return Landmark(xyz=np.asarray(xyz, float), uv=np.zeros(2), visible=visible)


def _obs(landmarks):
    return Obs(
        rgb={"c": np.zeros((2, 2, 3), np.uint8)},
        depth={"c": np.zeros((2, 2), np.float32)},
        cam_K={"c": np.eye(3)}, cam_T={"c": np.eye(4)},
        garment_mask=np.zeros((2, 2), np.uint8), landmarks=landmarks, t=0.0,
    )


def test_resolve_visible_vs_occluded():
    obs = _obs({"collar": _lm([1, 2, 3]), "hem_L": _lm([0, 0, 0], visible=False)})
    assert np.allclose(resolve_point("collar", obs), [1, 2, 3])
    assert resolve_point("hem_L", obs) is None          # occluded -> None
    assert resolve_point("corner_TR", obs) is None       # absent -> None


def test_fold_line_proxies_to_centerline():
    obs = _obs({"centerline": _lm([0.5, 0.5, 0])})
    assert np.allclose(resolve_point(f"{FOLD_LINE_PREFIX}0", obs), [0.5, 0.5, 0])


def test_visible_centroid():
    obs = _obs({"a": _lm([0, 0, 0]), "b": _lm([2, 0, 0]), "c": _lm([0, 3, 0], visible=False)})
    assert np.allclose(visible_centroid(obs), [1, 0, 0])  # occluded excluded


def test_clip_step_respects_limit():
    big = np.array([1.0, 0.0, 0.0])
    assert np.isclose(np.linalg.norm(clip_step(big)), MAX_D_POS)
    small = np.array([0.001, 0.0, 0.0])
    assert np.allclose(clip_step(small), small)


def test_skill_targets_and_grippers():
    obs = _obs({"collar": _lm([1, 0, 0]), "hem_L": _lm([0, 1, 0]), "centerline": _lm([0, 0, 1])})
    assert np.allclose(GraspSkill("collar", "L").target(obs), [1, 0, 0])
    assert GraspSkill.terminal_gripper == 1.0
    assert np.allclose(FoldSkill("collar", "hem_L").target(obs), [0, 1, 0])
    assert FoldSkill.terminal_gripper == 1.0
    assert np.allclose(SmoothSkill("garment").target(obs) is not None and
                       SmoothSkill("garment").target(obs), np.mean([[1, 0, 0], [0, 1, 0], [0, 0, 1]], axis=0))
    assert SmoothSkill.terminal_gripper == 0.0
    assert ReleaseSkill("L").target(obs) is None
    assert ReleaseSkill.terminal_gripper == 0.0


def test_skill_for_binds_each_dsl_op():
    assert isinstance(skill_for(Grasp("collar", "L")), GraspSkill)
    assert isinstance(skill_for(Fold("collar", "hem_L")), FoldSkill)
    assert isinstance(skill_for(Smooth("garment")), SmoothSkill)
    assert isinstance(skill_for(Release("L")), ReleaseSkill)


def test_compositions_only_reference_primitives():
    assert set(PRIMITIVES) == {"grasp", "fold", "smooth", "release"}
    for name, seq in COMPOSITIONS.items():
        assert all(step in PRIMITIVES for step in seq), name
