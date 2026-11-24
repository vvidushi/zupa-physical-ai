"""Model 1 training interface: episodes -> (demo, observation, action chunk) batches -> loss.

WORKFLOW 4.1 steps 2-3. The batch format and ``train_step`` are the interface;
``ActionChunkHead`` is a small reference head that proves the pipeline trains.
The LeRobot ACT backbone (298-83/84) replaces the head behind the same batch
format, so the encoder, the data path and the policy do not change.

Training data is dev procedures only: ``ChunkDataset`` calls the loader guard,
which raises if a held-out procedure is requested for training.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from zupa.interfaces.constants import ACTION_CHUNK, DEMO_FRAMES, MAX_D_POS, MAX_D_ROT
from zupa.interfaces.loaders import assert_not_heldout
from zupa.interfaces.schema import Action, Episode, Step
from zupa.models.encoder import DemoEncoder

ACTION_DIM = 14  # bimanual L+R: (d_pos(3) + d_rot(3) + gripper(1)) x 2
_ARM_SCALE = [MAX_D_POS] * 3 + [MAX_D_ROT] * 3 + [1.0]
_SCALE = np.array(_ARM_SCALE * 2)  # actions trained in [-1, 1]


def action_to_vec(a: Action) -> np.ndarray:
    v = np.concatenate([
        np.asarray(a.d_pos, float), np.asarray(a.d_rot, float), [a.gripper],
        np.asarray(a.right_d_pos, float), np.asarray(a.right_d_rot, float), [a.right_gripper],
    ])
    return v / _SCALE


def vec_to_action(v: np.ndarray) -> Action:
    v = np.asarray(v, float) * _SCALE
    return Action(
        d_pos=np.clip(v[:3], -MAX_D_POS, MAX_D_POS),
        d_rot=np.clip(v[3:6], -MAX_D_ROT, MAX_D_ROT),
        gripper=float(np.clip(v[6], 0.0, 1.0)),
        right_d_pos=np.clip(v[7:10], -MAX_D_POS, MAX_D_POS),
        right_d_rot=np.clip(v[10:13], -MAX_D_ROT, MAX_D_ROT),
        right_gripper=float(np.clip(v[13], 0.0, 1.0)),
    )


def chunk(steps: list[Step], t: int, horizon: int = ACTION_CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """Actions t..t+H-1 as (H, 14), and an (H,) mask that is True past the episode's end (ACT's is_pad)."""
    acts = np.zeros((horizon, ACTION_DIM), np.float32)
    pad = np.ones(horizon, bool)
    for k in range(horizon):
        if t + k < len(steps):
            acts[k] = action_to_vec(steps[t + k].action)
            pad[k] = False
    return acts, pad


class ChunkDataset(Dataset):
    """One item per episode step. Frozen-encoder features are computed once and cached."""

    def __init__(self, episodes: list[Episode], encoder: DemoEncoder, split: str = "train",
                 horizon: int = ACTION_CHUNK):
        assert_not_heldout({e.procedure_id for e in episodes}, split)
        assert_not_heldout({e.demo.procedure_id for e in episodes}, split)
        self.items = []
        for ep in episodes:
            if ep.demo.procedure_id != ep.procedure_id:
                raise ValueError("training demo and rollout must have the same procedure_id")
            demo = encoder.encode_demo(ep.demo).tokens.cpu()
            obs = encoder.encode_frames([s.obs for s in ep.steps]).cpu()
            for t in range(len(ep.steps)):
                acts, pad = chunk(ep.steps, t, horizon)
                self.items.append({
                    "demo_tokens": demo, "obs_feat": obs[t],
                    "obs_t": torch.tensor([ep.steps[t].obs.t], dtype=torch.float32),
                    "prev_action": torch.from_numpy(
                        action_to_vec(ep.steps[t - 1].action).astype(np.float32)
                        if t else np.zeros(ACTION_DIM, dtype=np.float32)),
                    "actions": torch.from_numpy(acts), "is_pad": torch.from_numpy(pad),
                })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


class ActionChunkHead(nn.Module):
    """Reference ACT-style head: transformer over [demo tokens | obs token | H queries] -> H actions.

    ``use_demo=False`` drops the demo tokens: the WORKFLOW 4.1 ablation (with vs
    without demo conditioning) without changing anything else.
    """

    def __init__(self, feat_dim: int, d_model: int = 256, layers: int = 4, heads: int = 8,
                 horizon: int = ACTION_CHUNK, demo_frames: int = DEMO_FRAMES, use_demo: bool = True):
        super().__init__()
        self.horizon, self.use_demo = horizon, use_demo
        self.proj = nn.Linear(feat_dim, d_model)
        self.time_proj = nn.Linear(1, d_model)
        self.prev_action_proj = nn.Linear(ACTION_DIM, d_model)
        self.pos = nn.Parameter(torch.zeros(demo_frames + 1 + horizon, d_model))
        self.queries = nn.Parameter(torch.zeros(horizon, d_model))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, ACTION_DIM)

    def forward(self, demo_tokens: torch.Tensor, obs_feat: torch.Tensor,
                obs_t: torch.Tensor | None = None,
                prev_action: torch.Tensor | None = None) -> torch.Tensor:
        """Demo, image, time, and previous command -> (B, H, 14) actions."""
        b, t = demo_tokens.shape[:2]
        demo = self.proj(demo_tokens) + self.pos[:t]
        obs = self.proj(obs_feat).unsqueeze(1) + self.pos[t:t + 1]
        if obs_t is not None:
            obs = obs + self.time_proj(obs_t).unsqueeze(1)
        if prev_action is not None:
            obs = obs + self.prev_action_proj(prev_action).unsqueeze(1)
        q = self.queries.expand(b, -1, -1) + self.pos[t + 1:t + 1 + self.horizon]
        seq = torch.cat([demo, obs, q] if self.use_demo else [obs, q], dim=1)
        return self.out(self.body(seq)[:, -self.horizon:])


def chunk_loss(pred: torch.Tensor, actions: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
    """L1 over real (non-padded) steps, as in ACT."""
    err = (pred - actions).abs().mean(dim=-1)
    keep = (~is_pad).float()
    return (err * keep).sum() / keep.sum().clamp(min=1.0)


def train_step(head: ActionChunkHead, batch: dict, optimizer: torch.optim.Optimizer) -> float:
    head.train()
    pred = head(batch["demo_tokens"], batch["obs_feat"], batch.get("obs_t"),
                batch.get("prev_action"))
    loss = chunk_loss(pred, batch["actions"], batch["is_pad"])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def scripted_episode(env, procedure_id: str, level: str = "L0", seed: int = 0,
                     demo_seed: int | None = None, max_steps: int = 200) -> Episode:
    """A training tuple from the shared env: a scripted demo of the procedure, then a scripted
    rollout on another scene of the same procedure (WORKFLOW 2.4, dev procedures only)."""
    from zupa.envs.scripted import PickPlacePolicy, record_demo

    demo = record_demo(env, procedure_id, level, seed + 1000 if demo_seed is None else demo_seed)
    obs = env.reset(procedure_id=procedure_id, level=level, seed=seed)
    expert = PickPlacePolicy()
    expert.reset(demo)
    steps = []
    for _ in range(max_steps):
        action = expert.act(obs)
        if action is None:
            break
        steps.append(Step(obs=obs, action=action))
        obs = env.step(action)
    garment = env.garment.kind if env.garment is not None else ""
    return Episode(demo=demo, steps=steps, procedure_id=procedure_id, garment_id=garment,
                   seed=seed, source="softgym")


def collate(items: list[dict]) -> dict:
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


__all__ = [
    "ACTION_DIM", "ActionChunkHead", "ChunkDataset", "action_to_vec", "chunk",
    "chunk_loss", "collate", "scripted_episode", "train_step", "vec_to_action",
]
