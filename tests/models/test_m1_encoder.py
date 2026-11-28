"""298-68 smoke test: shared demo encoder + Model 1 training interface, on the shared env."""
import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from envs import make_env  # noqa: E402
from eval.harness import run_trial  # noqa: E402
from eval.metrics import FoldTemplate  # noqa: E402
from interfaces.constants import ACTION_CHUNK, DEMO_FRAMES, MAX_D_POS  # noqa: E402
from interfaces.loaders import HeldOutLeakError  # noqa: E402
from interfaces.encoder import DemoEncoder  # noqa: E402
from Model_1.policy import DemoConditionedACT  # noqa: E402
from Model_1.train import (  # noqa: E402
    ActionChunkHead,
    ChunkDataset,
    action_to_vec,
    collate,
    scripted_episode,
    train_step,
    vec_to_action,
)

PID = "fold_napkin_triangle"


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return DemoEncoder(pretrained=False, image_size=64)   # no download, small images: fast


@pytest.fixture(scope="module")
def episode():
    return scripted_episode(make_env(), PID, "L0", seed=0)


def _params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_encoder_is_frozen_and_deterministic(encoder, episode):
    assert not any(p.requires_grad for p in encoder.parameters())
    a = encoder.encode_demo(episode.demo)
    b = encoder.encode_demo(episode.demo)
    assert a.tokens.shape == (DEMO_FRAMES, encoder.dim)
    assert a.z_demo.shape == (encoder.dim,)
    assert torch.equal(a.z_demo, b.z_demo)


def test_encoder_tells_different_demos_apart(encoder, episode):
    other = scripted_episode(make_env(), "fold_tshirt_basic", "L0", seed=0)
    za = encoder.encode_demo(episode.demo).z_demo
    zb = encoder.encode_demo(other.demo).z_demo
    assert not torch.allclose(za, zb)


def test_action_round_trip_respects_limits():
    v = np.array([2.0, -2.0, 0.5, 0, 0, 0, 1.4, -2.0, 2.0, 0.25, 0, 0, 0, -0.3])  # 14-D bimanual out-of-range
    a = vec_to_action(v)
    assert np.all(np.abs(a.d_pos) <= MAX_D_POS) and 0.0 <= a.gripper <= 1.0
    assert np.all(np.abs(a.right_d_pos) <= MAX_D_POS) and 0.0 <= a.right_gripper <= 1.0
    assert np.allclose(action_to_vec(a)[2], 0.5)
    assert np.allclose(action_to_vec(a)[9], 0.25)


def test_dataset_refuses_held_out_procedures(encoder, episode):
    leaked = dataclasses.replace(episode, procedure_id="fold_tshirt_military")   # held out
    with pytest.raises(HeldOutLeakError):
        ChunkDataset([episode, leaked], encoder, split="train")
    leaked_demo = dataclasses.replace(episode.demo, procedure_id="fold_tshirt_military")
    with pytest.raises(HeldOutLeakError):
        ChunkDataset([dataclasses.replace(episode, demo=leaked_demo)], encoder, split="train")
    wrong_dev_demo = dataclasses.replace(episode.demo, procedure_id="fold_towel_half")
    with pytest.raises(ValueError, match="same procedure_id"):
        ChunkDataset([dataclasses.replace(episode, demo=wrong_dev_demo)], encoder, split="train")


def test_training_reduces_loss_and_leaves_encoder_untouched(encoder, episode):
    torch.manual_seed(0)
    data = ChunkDataset([episode], encoder)
    batch = collate([data[i] for i in range(len(data))])
    assert batch["actions"].shape == (len(data), ACTION_CHUNK, 14)
    head = ActionChunkHead(encoder.dim, d_model=64, layers=2, heads=4)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    before = _params(encoder)
    losses = [train_step(head, batch, opt) for _ in range(60)]
    assert losses[-1] < 0.5 * losses[0]
    assert all(torch.equal(x, y) for x, y in zip(before, _params(encoder)))


def test_no_demo_ablation_runs(encoder, episode):
    data = ChunkDataset([episode], encoder)
    batch = collate([data[0], data[1]])
    head = ActionChunkHead(encoder.dim, d_model=64, layers=1, heads=4, use_demo=False)
    assert head(batch["demo_tokens"], batch["obs_feat"]).shape == (2, ACTION_CHUNK, 14)


def test_chunk_dataset_and_head_use_observation_time_and_previous_action(encoder, episode):
    data = ChunkDataset([episode], encoder)
    assert data[0]["obs_t"].shape == (1,)
    assert data[0]["obs_t"].item() == pytest.approx(episode.steps[0].obs.t)
    assert np.allclose(data[0]["prev_action"].numpy(), 0)
    assert np.allclose(data[1]["prev_action"].numpy(),
                       action_to_vec(episode.steps[0].action))
    head = ActionChunkHead(encoder.dim, d_model=64, layers=1, heads=4).eval()
    item = data[0]
    with torch.no_grad():
        args = (item["demo_tokens"].unsqueeze(0), item["obs_feat"].unsqueeze(0))
        previous = item["prev_action"].unsqueeze(0)
        a = head(*args, torch.tensor([[0.0]]), previous)
        b = head(*args, torch.tensor([[1.0]]), previous)
        c = head(*args, torch.tensor([[0.0]]), torch.ones_like(previous))
    assert not torch.allclose(a, b)
    assert not torch.allclose(a, c)


def test_policy_runs_through_the_harness_without_updating_weights(encoder, episode):
    head = ActionChunkHead(encoder.dim, d_model=64, layers=1, heads=4)
    policy = DemoConditionedACT(encoder, head, max_actions=20)
    before = _params(encoder) + _params(head)
    flat = make_env().reset(PID, "L0", 0)
    template = FoldTemplate(PID, flat.garment_mask, {n: lm.xyz for n, lm in flat.landmarks.items()})
    rec = run_trial(policy, make_env(), episode.demo, PID, "L0", 0, template)
    assert rec.action_count == 20
    for step in rec.steps:
        assert np.linalg.norm(step.action.d_pos) <= np.sqrt(3) * MAX_D_POS + 1e-9
        assert 0.0 <= step.action.gripper <= 1.0
    assert all(torch.equal(x, y) for x, y in zip(before, _params(encoder) + _params(head)))
