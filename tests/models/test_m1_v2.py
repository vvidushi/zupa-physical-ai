"""Model 1 v2: within-trial features, the pointer head, takeover bookkeeping and the DITTO comparison."""
import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from Model_1.act_v2 import (
    HAND_DIM,
    HAND_E,
    N_LM,
    ACTv2Head,
    V2Config,
    hand_tokens,
    proprio,
    release_counts,
    seen_landmarks,
)
from Model_1.compare_ditto import mcnemar_exact, report
from Model_1.grid_data import check_seeds


def test_seen_landmarks_holds_hidden_points_at_last_visible_position():
    lm = np.zeros((3, N_LM, 5), np.float32)
    lm[..., 4] = 1
    lm[:, 0, :3] = [[0.0, 0, 0], [1, 1, 1], [2, 2, 2]]      # true positions (simulator truth)
    lm[:, 0, 3] = [1, 0, 0]                                   # seen only at t = 0
    out = seen_landmarks(lm)
    assert np.allclose(out[:, 0, :3], 0.0)                    # never reveals the hidden motion
    lm[2, 0, 3] = 1
    assert np.allclose(seen_landmarks(lm)[2, 0, :3], 2.0)     # updates once visible again


def test_release_counts_counts_closed_to_open_transitions_per_hand():
    grip = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0], [0, 0]], np.float32)
    assert release_counts(grip).tolist() == [[0, 0], [0, 0], [0, 0], [1, 0], [1, 1], [1, 1], [2, 1]]


def test_hand_tokens_mark_grasp_and_release_events():
    t = np.arange(6, dtype=np.float32)
    pos = np.zeros((6, 2, 3), np.float32)
    pos[:, 0] = [[0.1, 0, 0]] * 6
    grip = np.array([[0, 0], [1, 0], [1, 0], [0, 0], [0, 0], [0, 0]], np.float32)
    frame_lm = np.zeros((2, N_LM, 5), np.float32)
    frame_lm[..., 4] = 1
    frame_lm[:, 3, :3] = [0.1, 0, 0]                          # landmark 3 sits under the left gripper
    tok, mask = hand_tokens(t, pos, grip, np.array([0.0, 5.0]), frame_lm)
    assert tok.shape == (2 * HAND_E, HAND_DIM) and mask.tolist()[:3] == [True, True, False]
    assert not mask[HAND_E:].any()                            # the right hand never moved
    assert tok[0, 3] == 1.0 and tok[1, 3] == 0.0              # close, then open
    assert tok[0, 6 + 3] == pytest.approx(0.0)                # zero distance to the grasped landmark


@pytest.mark.parametrize("use_hands", [False, True])
def test_pointer_head_shapes_and_hand_padding(use_hands):
    torch.manual_seed(0)
    cfg = V2Config(d_model=32, layers=1, heads=4, dropout=0.0, action_mode="pointer",
                   use_progress=True, lm_memory=True, use_hands=use_hands)
    head = ACTv2Head(cfg).eval()
    b = {"demo_feat": torch.randn(2, 11, 512), "demo_lm": torch.randn(2, 11, N_LM * 5),
         "obs_feat": torch.randn(2, 512), "t": torch.zeros(2, 1),
         "proprio": torch.from_numpy(np.stack([proprio(np.zeros((2, 3)), np.zeros(2), np.zeros(14),
                                                       np.array([1.0, 0.0]))] * 2)),
         "lm": torch.cat([torch.randn(2, N_LM, 10), torch.ones(2, N_LM, 1)], -1)}
    assert b["proprio"].shape[-1] == 6 + 2 + 14 + 2
    if use_hands:
        mask = torch.zeros(2, 2 * HAND_E, dtype=torch.bool)
        mask[:, :2] = True
        b |= {"hand_tok": torch.randn(2, 2 * HAND_E, HAND_DIM), "hand_mask": mask}
    out, done = head(b)
    assert out["target"].shape == (2, cfg.horizon, 2, 3) and done.shape == (2, cfg.horizon)
    if use_hands:                                             # padded hand tokens must not matter
        b2 = dict(b, hand_tok=b["hand_tok"].clone())
        b2["hand_tok"][:, 2:] = 100.0
        out2, _ = head(b2)
        assert torch.allclose(out["target"], out2["target"], atol=1e-5)


def test_training_seeds_may_not_touch_matched_scenes_or_demos():
    with pytest.raises(ValueError):
        check_seeds([0, 100])
    with pytest.raises(ValueError):
        check_seeds([1001])
    check_seeds([100, 189])


def test_mcnemar_and_paired_report():
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == 1.0
    a = {("p", "L0", s, "none"): s < 6 for s in range(10)}
    d = {("p", "L0", s, "none"): s < 3 for s in range(10)}
    text = report(a, d)
    assert "60.0% (6/10)" in text and "30.0% (3/10)" in text and "3 / 3 / 0 / 4" in text


def test_distinct_waypoints_collapse_repeats_and_split_on_gripper_changes():
    from Model_1.act_v2 import distinct_waypoints
    w = np.zeros((5, 2, 3), np.float32)
    w[2:] = 0.1                                               # two steps on one point, then three on another
    acts = np.zeros((5, 14), np.float32)
    acts[4, 6] = 1.0                                          # the last step closes the left gripper in place
    seg, dwp, dg = distinct_waypoints(w, acts)
    assert seg.tolist() == [0, 0, 1, 1, 2]
    assert len(dwp) == 3 and dg[:, 0].tolist() == [0, 0, 1]


def test_distinct_waypoints_stay_inside_the_workspace():
    from envs.cloth_env import WORKSPACE_HI
    from Model_1.act_v2 import distinct_waypoints
    w = np.full((1, 2, 3), 0.0, np.float32)
    w[0, :, 2] = WORKSPACE_HI[2] + 0.05                       # above the ceiling, as the pants arc goes
    _, dwp, _ = distinct_waypoints(w, np.zeros((1, 14), np.float32))
    assert (dwp[..., 2] <= WORKSPACE_HI[2] + 1e-6).all()


def test_occlusion_augmentation_hides_one_landmark_at_its_last_seen_position():
    import random as _random

    from Model_1.act_v2 import occlude_one
    lm_seen = np.zeros((20, N_LM, 5), np.float32)
    lm_seen[..., 3:5] = 1
    lm_seen[:, :, 0] = np.arange(20, dtype=np.float32)[:, None]   # every landmark drifts along x
    out = occlude_one(lm_seen, 15, lm_seen[15], steps=10, rng=_random.Random(0))
    hidden = np.flatnonzero(out[:, 3] < 0.5)
    assert len(hidden) == 1
    k = hidden[0]
    assert 5 <= out[k, 0] <= 14                                   # held where it was last seen, before step 15
    assert np.array_equal(np.delete(out, k, 0), np.delete(lm_seen[15], k, 0))
    assert np.array_equal(occlude_one(lm_seen, 0, lm_seen[0], steps=10), lm_seen[0])   # never at t = 0
