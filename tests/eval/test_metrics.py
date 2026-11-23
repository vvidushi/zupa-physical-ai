import numpy as np

from zupa.envs import make_env
from zupa.envs.scripted import record_demo, template_from_demo
from zupa.eval.metrics import align_mask, aligned_landmark_error, mask_iou, success_aligned


def test_iou_identical():
    m = np.zeros((10, 10), dtype=np.uint8)
    m[2:8, 2:8] = 1
    assert mask_iou(m, m) == 1.0


def test_iou_disjoint():
    a = np.zeros((10, 10), dtype=np.uint8); a[0:3, 0:3] = 1
    b = np.zeros((10, 10), dtype=np.uint8); b[7:10, 7:10] = 1
    assert mask_iou(a, b) == 0.0


def test_iou_empty_is_zero_not_nan():
    z = np.zeros((10, 10), dtype=np.uint8)
    assert mask_iou(z, z) == 0.0


# --- pose-aligned rule (298-77 round 2) ---------------------------------------

def test_align_mask_recovers_a_shift():
    t = np.zeros((60, 80), dtype=np.uint8); t[10:30, 10:40] = 1
    m = np.roll(np.roll(t, 15, axis=0), 20, axis=1)
    assert mask_iou(m, t) < 0.3
    iou, _ = align_mask(m, t)
    assert iou > 0.95


def test_aligned_rule_ignores_position_but_not_shape():
    env = make_env("grid")
    demo = record_demo(env, "fold_towel_half", "L0", 0)
    target = template_from_demo(demo)
    final = demo.frames[-1]
    assert target.landmark_uv is not None and target.visible is not None
    assert success_aligned(final, target, tau=0.8, eps=0.05)
    assert not success_aligned(demo.frames[0], target, tau=0.8, eps=0.05)   # unfolded towel
    env.close()


def test_too_few_shared_landmarks_is_a_failure():
    env = make_env("grid")
    demo = record_demo(env, "fold_towel_half", "L0", 0)
    target = template_from_demo(demo)
    target.visible = dict.fromkeys(target.visible, False)
    assert aligned_landmark_error(demo.frames[-1], target, np.eye(2, 3)) == float("inf")
    env.close()
