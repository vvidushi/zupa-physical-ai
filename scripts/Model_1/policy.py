"""Model 1: demo-conditioned ACT/SmolVLA. Direct action-chunk prediction. The only model that must be COMPLETE by end of 298A.

Owner: R2 · Workflow phase: Phase 4.1

``reset`` encodes the one demonstration with the frozen shared encoder, under
``torch.no_grad`` and with every module in eval mode, so no weight can change
at inference (the zero-update constraint). ``act`` predicts an action chunk of
``ACTION_CHUNK`` steps from the current observation and executes it before
predicting the next one.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from interfaces.schema import Action, Demo, Obs
from interfaces.base import ZeroUpdatePolicy
from interfaces.encoder import DemoEncoder
from Model_1.train import ACTION_DIM, ActionChunkHead, action_to_vec, vec_to_action


def load_policy(ckpt_path: str, device: str = "cpu") -> "DemoConditionedACT":
    """Rebuild the zero-update policy from a `best.pt` written by `Model_1/run_m1.py`."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    head = ActionChunkHead(**ck["model_cfg"])
    head.load_state_dict(ck["model"])
    enc = ck["encoder_cfg"]
    if "encoder_state" not in ck and not enc["pretrained"]:
        raise ValueError("checkpoint is missing its random encoder weights and cannot be restored")
    encoder = DemoEncoder(enc["backbone"], pretrained=enc["pretrained"] and "encoder_state" not in ck)
    if "encoder_state" in ck:
        encoder.load_state_dict(ck["encoder_state"])
    return DemoConditionedACT(encoder.to(device), head.to(device))


class DemoConditionedACT(ZeroUpdatePolicy):
    name = "m1_act"

    def __init__(self, encoder: DemoEncoder, head: ActionChunkHead,
                 execute: int | None = None, max_actions: int | None = None):
        self.encoder, self.head = encoder, head
        self.execute = execute or head.horizon       # actions run per predicted chunk
        self.max_actions = max_actions

    def reset(self, demo: Demo) -> None:
        self.encoder.eval()
        self.head.eval()
        with torch.no_grad():
            self._demo = self.encoder.encode_demo(demo).tokens.unsqueeze(0)
        self._queue: deque[Action] = deque()
        self._count = 0
        self._previous = np.zeros(ACTION_DIM, dtype=np.float32)

    def act(self, obs: Obs) -> Action | None:
        if self.max_actions is not None and self._count >= self.max_actions:
            return None
        if not self._queue:
            with torch.no_grad():
                feat = self.encoder.encode_obs(obs).unsqueeze(0)
                time = torch.tensor([[obs.t]], dtype=feat.dtype, device=feat.device)
                previous = torch.tensor(self._previous, dtype=feat.dtype,
                                        device=feat.device).unsqueeze(0)
                chunk = self.head(self._demo, feat, time, previous)[0].cpu().numpy()
            self._queue.extend(vec_to_action(v) for v in chunk[:self.execute])
        self._count += 1
        action = self._queue.popleft()
        self._previous = action_to_vec(action).astype(np.float32)
        return action
