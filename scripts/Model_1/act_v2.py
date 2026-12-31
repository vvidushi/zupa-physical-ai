"""Model 1 v2: demo-conditioned ACT trained in the harness's own simulator.

Why v2. v1 (``run_m1.py`` on Azure prod-v1) scored 0/504 on the matched grid
harness, ending no better than a policy that does nothing. Four causes, each
fixed here without changing what Model 1 is (a demo-conditioned action-chunking
transformer over a frozen shared encoder, zero weight updates at test time):

  1. Domain: trained on SoftGym/Flat'n'Fold keyframes, tested on the grid
     renderer. v2 trains on grid expert episodes (``grid_data.py``), on
     development procedures and on seeds disjoint from the evaluation scenes.
  2. No proprioception: ``Obs`` has no gripper pose, and a 4-pixel gripper does
     not survive a 224 px resize and global pooling. v2 dead-reckons both
     grippers from GRIPPER_HOME through its own executed actions, as the
     scripted expert and Model 3 do.
  3. No spatial precision: one pooled ResNet vector per frame cannot place a
     corner to 3 cm. v2 adds one token per landmark from ``Obs.landmarks`` (the
     shared perception output DITTO and the expert also read), with its offset
     from each gripper. ``--no-landmarks`` keeps the image-only variant.
  4. Open loop with no stop: v1 executed whole 16-step chunks and could never
     finish. v2 re-plans every ``execute`` steps and predicts a done flag.

The demo is read the same way as v1 (11 frame features through the frozen
encoder) plus, with landmarks on, each demo frame's landmark layout relative to
the demo's starting centroid, so the policy sees which parts moved where.

Within-trial state (allowed by the 298B rules: "update its estimate ... within a
trial", reset between trials):
  * ``lm_memory``: a hidden landmark keeps the position where it was last seen,
    as the scripted expert does. ``Obs`` carries simulator truth for hidden
    landmarks; reading it would let the policy see through occlusion.
  * ``use_progress``: per hand, how many grasp-release cycles it has completed.
    Without it the policy cannot tell a finished fold from an unstarted one and
    re-grasps after the fold is done.

``Demo.hands`` is read only with ``use_hands`` (a separate, opt-in variant):
each hand's grasp and release events become demo tokens, with the event's
distance to every landmark in the nearest demo frame. DITTO reads the same
tracks; without the flag, Model 1 sees demo frames only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from interfaces.base import ZeroUpdatePolicy
from interfaces.constants import ACTION_CHUNK, DEMO_FRAMES, LANDMARK_NAMES, MAX_D_POS
from interfaces.encoder import DemoEncoder
from interfaces.schema import Action, Demo, Obs
from torch import nn
from torch.nn import functional as F

from Model_1.grid_data import LM_DIM, advance_ee, landmark_array
from Model_1.plan_prior import (
    FOLLOW_SHARE,
    PLAN_DIM,
    PLAN_MAX,
    follow_share,
    plan_for_episode,
    plan_for_trial,
    plan_tokens,
)
from Model_1.train import _SCALE, ACTION_DIM, vec_to_action

N_LM = len(LANDMARK_NAMES)
POS_SCALE = 0.3          # metres -> roughly unit range for landmark / gripper coordinates
FEAT_DIM = 512


# --- feature construction (identical in training and at test time) ------------------

def lm_features(lm: np.ndarray, ee: np.ndarray) -> np.ndarray:
    """(12, 11): xyz, xyz - left gripper, xyz - right gripper (scaled), visible, present."""
    xyz, flags = lm[..., :3], lm[..., 3:]
    present = flags[..., 1:2]
    rel_l = (xyz - ee[..., 0:1, :]) * present
    rel_r = (xyz - ee[..., 1:2, :]) * present
    return np.concatenate([xyz / POS_SCALE, rel_l / POS_SCALE, rel_r / POS_SCALE, flags], -1)


def demo_lm_features(lm: np.ndarray) -> np.ndarray:
    """(T, 12*5): each demo frame's landmarks relative to frame 0's present-landmark centroid."""
    present0 = lm[0, :, 4:5]
    c = (lm[0, :, :3] * present0).sum(0) / max(float(present0.sum()), 1.0)
    out = lm.copy()
    out[..., :3] = (lm[..., :3] - c) * lm[..., 4:5] / POS_SCALE
    return out.reshape(len(lm), -1)


def proprio(ee: np.ndarray, grip: np.ndarray, prev: np.ndarray, cycles: np.ndarray | None = None) -> np.ndarray:
    """(6 + 2 + 14 [+ 2],) gripper positions, gripper states, previous normalised action
    [, completed grasp-release cycles per hand / 4]."""
    parts = [ee.reshape(-1) / POS_SCALE, grip, prev] + ([np.asarray(cycles, np.float32) / 4.0]
                                                       if cycles is not None else [])
    return np.concatenate(parts).astype(np.float32)


def seen_landmarks(lm: np.ndarray) -> np.ndarray:
    """(T, 12, 5) with each hidden landmark held at its last visible position (the
    first frame is taken as seen, as the expert's tracker does)."""
    out, last = lm.copy(), lm[0, :, :3].copy()
    for t in range(len(lm)):
        vis = lm[t, :, 3] > 0.5
        last[vis] = lm[t, vis, :3]
        out[t, :, :3] = last
    return out


def release_counts(grip: np.ndarray) -> np.ndarray:
    """(T, 2): per hand, closed-to-open transitions up to and including step t."""
    g = np.asarray(grip) >= 0.5
    rel = np.zeros_like(g, dtype=np.float32)
    rel[1:] = (g[:-1] & ~g[1:])
    return np.cumsum(rel, 0).astype(np.float32)


HAND_E = 6          # grasp/release events kept per hand
HAND_DIM = 6 + N_LM


def hand_tokens(t: np.ndarray, pos: np.ndarray, grip: np.ndarray, frame_t: np.ndarray,
                frame_lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2*HAND_E, HAND_DIM) tokens and a (2*HAND_E,) validity mask from demo hand tracks.

    Per event: position relative to the demo's starting landmark centroid, close
    (1) or open (0), hand, order, and its distance to each landmark in the demo
    frame nearest in time (0 for absent landmarks)."""
    present0 = frame_lm[0, :, 4:5]
    c = (frame_lm[0, :, :3] * present0).sum(0) / max(float(present0.sum()), 1.0)
    tok = np.zeros((2 * HAND_E, HAND_DIM), np.float32)
    mask = np.zeros(2 * HAND_E, bool)
    g = np.asarray(grip) >= 0.5
    for h in range(2):
        ks = [k for k in range(1, len(g)) if g[k, h] != g[k - 1, h]][:HAND_E]
        for j, k in enumerate(ks):
            f = int(np.argmin(np.abs(frame_t - t[k])))
            lm = frame_lm[f]
            dist = np.linalg.norm(lm[:, :3] - pos[k, h], axis=1) * lm[:, 4]
            tok[h * HAND_E + j] = np.concatenate([(pos[k, h] - c) / POS_SCALE, [float(g[k, h]), float(h),
                                                  j / HAND_E], dist / POS_SCALE])
            mask[h * HAND_E + j] = True
    return tok, mask


# --- model ------------------------------------------------------------------------

@dataclass
class V2Config:
    d_model: int = 256
    layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    horizon: int = ACTION_CHUNK
    use_landmarks: bool = True
    use_prev: bool = True             # feed the previous action back in (copycat risk)
    action_mode: str = "delta"        # "delta": regress 14-D steps; "pointer": landmark-pointer waypoints
    lm_memory: bool = False           # hidden landmarks at their last seen position
    use_progress: bool = False        # completed grasp-release cycles per hand in proprio
    use_hands: bool = False           # demo grasp/release events from Demo.hands (opt-in variant)
    labels: str = "step"              # pointer targets: "step" (expert's waypoint at each future step) or
                                      # "distinct" (the next distinct waypoints, pursued until reached)
    use_plan: bool = False            # v7: the demo hand path aligned onto the live scene (plan_prior.py)
                                      # as extra tokens and pointer targets; reads Demo.hands
    follow: bool = False              # v8: a learned switch: replay the aligned demo path exactly, or act
                                      # on its own (needs use_plan)


class ACTv2Head(nn.Module):
    """Transformer over [demo tokens | obs image | proprio | landmark tokens | H queries]."""

    def __init__(self, cfg: V2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.demo_img = nn.Linear(FEAT_DIM, d)
        self.demo_lm = nn.Linear(N_LM * LM_DIM, d) if cfg.use_landmarks else None
        self.demo_pos = nn.Parameter(torch.zeros(DEMO_FRAMES, d))
        self.obs_img = nn.Linear(FEAT_DIM, d)
        self.time = nn.Linear(1, d)
        self.prop = nn.Sequential(nn.Linear(6 + 2 + ACTION_DIM + (2 if cfg.use_progress else 0), d),
                                  nn.GELU(), nn.Linear(d, d))
        if cfg.use_hands:
            self.hand = nn.Sequential(nn.Linear(HAND_DIM, d), nn.GELU(), nn.Linear(d, d))
            self.kind_hand = nn.Parameter(torch.zeros(d))
        if cfg.use_landmarks:
            self.lm = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d))
            self.lm_name = nn.Parameter(torch.zeros(N_LM, d))
        self.n_plan = PLAN_MAX if cfg.use_plan else 0
        if cfg.follow and not cfg.use_plan:
            raise ValueError("the follow switch reads the aligned plan: use use_plan=True")
        if cfg.use_plan:
            if cfg.action_mode != "pointer":
                raise ValueError("plan tokens are pointer targets: use action_mode='pointer'")
            self.plan = nn.Sequential(nn.Linear(PLAN_DIM, d), nn.GELU(), nn.Linear(d, d))
            self.kind_plan = nn.Parameter(torch.zeros(d))
            nn.init.normal_(self.kind_plan, std=0.02)
        self.kind = nn.Parameter(torch.zeros(5, d))          # demo, img, proprio, landmark, query
        self.queries = nn.Parameter(torch.zeros(cfg.horizon, d))
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, cfg.dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.layers)
        self.norm = nn.LayerNorm(d)
        if cfg.action_mode == "pointer":
            if not cfg.use_landmarks:
                raise ValueError("pointer actions need landmark tokens")
            # per hand: logits over 12 landmarks [+ the plan's key points] + its own gripper,
            # a 3-D offset, a gripper logit
            # [+ a follow logit (v8), read from the first query]
            self.out = nn.Linear(d, 2 * (N_LM + self.n_plan + 1) + 2 * 3 + 2 + 1 + int(cfg.follow))
        else:
            self.out = nn.Linear(d, ACTION_DIM + 1)          # 14 actions + done logit
        for p in (self.demo_pos, self.kind, self.queries):
            nn.init.normal_(p, std=0.02)
        if cfg.use_landmarks:
            nn.init.normal_(self.lm_name, std=0.02)

    def _proprio(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.use_prev:
            return x
        x = x.clone()
        x[..., 8:8 + ACTION_DIM] = 0                         # previous action sits after ee (6) + grip (2)
        return x

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        demo = self.demo_img(b["demo_feat"])
        if self.demo_lm is not None:
            demo = demo + self.demo_lm(b["demo_lm"])
        toks = [demo + self.demo_pos + self.kind[0],
                (self.obs_img(b["obs_feat"]) + self.time(b["t"])).unsqueeze(1) + self.kind[1],
                self.prop(self._proprio(b["proprio"])).unsqueeze(1) + self.kind[2]]
        if self.cfg.use_landmarks:
            toks.append(self.lm(b["lm"]) + self.lm_name + self.kind[3])
        n = toks[0].shape[0]
        pads = [torch.zeros(n, t.shape[1], dtype=torch.bool, device=demo.device) for t in toks]
        if self.cfg.use_hands:
            toks.append(self.hand(b["hand_tok"]) + self.kind_hand)
            pads.append(~b["hand_mask"])
        if self.cfg.use_plan:
            toks.append(self.plan(b["plan_tok"]) + self.kind_plan)
            pads.append(~b["plan_mask"])
        toks.append(self.queries.expand(n, -1, -1) + self.kind[4])
        pads.append(torch.zeros(n, self.cfg.horizon, dtype=torch.bool, device=demo.device))
        pad = torch.cat(pads, 1) if (self.cfg.use_hands or self.cfg.use_plan) else None
        h = self.norm(self.enc(torch.cat(toks, 1), src_key_padding_mask=pad))[:, -self.cfg.horizon:]
        y = self.out(h)
        if self.cfg.action_mode == "pointer":
            k = N_LM + self.n_plan + 1
            out = self._pointer(y, b)
            if self.cfg.follow:
                out["follow"] = y[:, 0, 2 * k + 9]                           # (B,)
            return out, y[..., 2 * k + 8]
        return y[..., :ACTION_DIM], y[..., ACTION_DIM]       # (B, H, 14), (B, H)

    def _pointer(self, y: torch.Tensor, b: dict) -> dict:
        """Waypoint per hand = softmax-weighted landmark (or own gripper) position + offset.

        The expert's grasp, place and arc points are landmarks, landmark means, or
        blends of two landmarks lifted in z, so pointing reaches them exactly
        where regressing a 14-D delta does not."""
        B, H, _ = y.shape
        P = self.n_plan
        k = N_LM + P + 1
        logits = y[..., :2 * k].view(B, H, 2, k)
        offset = torch.tanh(y[..., 2 * k:2 * k + 6].view(B, H, 2, 3)) * 0.15
        grip = y[..., 2 * k + 6:2 * k + 8]
        xyz = b["lm"][..., :3] * POS_SCALE                                # (B, 12, 3) metres
        present = b["lm"][..., 10] > 0.5                                  # (B, 12)
        ee = b["proprio"][..., :6].view(B, 2, 3) * POS_SCALE              # (B, 2, 3)
        parts = [xyz.unsqueeze(1).expand(B, 2, N_LM, 3)]
        allow = [present]
        if P:                                                             # each hand's own point in each plan step
            parts.append((b["plan_tok"][..., :6] * POS_SCALE).view(B, P, 2, 3).transpose(1, 2))
            allow.append(b["plan_mask"])
        parts.append(ee.unsqueeze(2))
        allow.append(torch.ones(B, 1, dtype=torch.bool, device=y.device))
        pts, allow = torch.cat(parts, 2), torch.cat(allow, 1)             # (B, 2, k, 3), (B, k)
        logits = logits.masked_fill(~allow[:, None, None, :], -1e4)
        w = torch.softmax(logits, -1)                                     # (B, H, 2, k)
        target = torch.einsum("bhik,bikc->bhic", w, pts) + offset         # (B, H, 2, 3)
        return {"target": target, "grip": grip, "weights": w}


# --- data -------------------------------------------------------------------------

def load_episodes(root: Path | list[Path], seeds: set[int] | None = None,
                  procedures: set[str] | None = None) -> list[dict]:
    eps = []
    roots = root if isinstance(root, (list, tuple)) else [root]
    for f in sorted(f for r in roots for f in Path(r).glob("*.npz") if not f.name.endswith(".tmp.npz")):
        z = np.load(f)
        if seeds is not None and int(z["seed"]) not in seeds:
            continue
        if procedures is not None and str(z["procedure"]) not in procedures:
            continue
        ep = {k: z[k] for k in ("feat", "lm", "ee", "grip", "t", "actions") + (("wp",) if "wp" in z else ())}
        ep.update(procedure=str(z["procedure"]), level=str(z["level"]), seed=int(z["seed"]))
        ep["feat"] = ep["feat"].astype(np.float32)
        ep["nact"] = (ep["actions"] / _SCALE).astype(np.float32)
        idx = np.linspace(0, len(ep["feat"]) - 1, DEMO_FRAMES).round().astype(int)
        ep["demo_feat"], ep["demo_lm"] = ep["feat"][idx], demo_lm_features(ep["lm"][idx])
        ep["lm_seen"] = seen_landmarks(ep["lm"])
        ep["cycles"] = release_counts(ep["grip"]) + z.get("cycles0", 0)
        ep["hand_tok"], ep["hand_mask"] = hand_tokens(ep["t"], ep["ee"], ep["grip"], ep["t"][idx], ep["lm"][idx])
        ep["is_demo"] = "kind" not in z or str(z["kind"]) == "expert"
        if "wp" in ep:
            ep["seg"], ep["dwp"], ep["dg"] = distinct_waypoints(ep["wp"], ep["actions"])
        eps.append(ep)
    return eps


def distinct_waypoints(wp: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse per-step waypoint labels into the sequence of distinct (waypoint, gripper) targets.

    The expert pursues each waypoint until reached, often over two steps (a full 5 cm
    step, then the remainder), so per-step labels repeat a waypoint with a timing the
    policy cannot see. Returns, per step, the index of the target being pursued, and the
    distinct targets (K, 2, 3) with their gripper commands (K, 2).

    Targets are clipped to the workspace: the expert's long pants arc rises above the
    ceiling, which its own unclipped position estimate does not notice, but a controller
    tracking the real gripper would chase for ever."""
    from envs.cloth_env import WORKSPACE_HI, WORKSPACE_LO
    g = (actions[:, [6, 13]] >= 0.5).astype(np.float32)
    if len(wp) == 0:
        return np.zeros(0, int), np.zeros((0, 2, 3), np.float32), np.zeros((0, 2), np.float32)
    change = np.ones(len(wp), bool)
    change[1:] = (np.abs(wp[1:] - wp[:-1]).max(axis=(1, 2)) > 1e-6) | (g[1:] != g[:-1]).any(1)
    return np.cumsum(change) - 1, np.clip(wp[change], WORKSPACE_LO, WORKSPACE_HI).astype(np.float32), g[change]


def _seed_worker(_: int) -> None:
    """Give each DataLoader worker its own NumPy stream (forked workers would share one)."""
    np.random.seed(torch.initial_seed() % 2 ** 32)


def occlude_one(lm_seen: np.ndarray, a: int, lm: np.ndarray, steps: int | None = None,
                rng=random) -> np.ndarray:
    """Training augmentation for the harness's ``landmark_occlusion``: one landmark goes
    unseen for ``steps`` steps in a window that covers step ``a``, so the policy sees it
    as it would at test time (marked hidden, held at its last seen position)."""
    if steps is None:
        from envs.cloth_env import OCCLUSION_STEPS
        steps = OCCLUSION_STEPS
    present = np.flatnonzero(lm[:, 4] > 0.5)
    if not len(present):
        return lm
    k = int(rng.choice(list(present)))
    t0 = max(1, a - rng.randrange(steps))                 # the harness hides from step 10 on, never at t = 0
    if t0 > a:
        return lm
    out = lm.copy()
    out[k, :3] = lm_seen[t0 - 1, k, :3]
    out[k, 3] = 0.0
    return out


def shift_plan(kp: np.ndarray, lo: float = 0.02, hi: float = 0.06, rng=np.random) -> np.ndarray:
    """Training augmentation for v7: move the whole plan 2-6 cm in the table plane, so it no
    longer matches the cloth (as after ``cloth_displacement``). Labels stay the expert's,
    so the policy learns to check the plan against the landmarks before following it."""
    ang = rng.uniform(0, 2 * np.pi)
    out = kp.copy()
    out[..., :2] += rng.uniform(lo, hi) * np.array([np.cos(ang), np.sin(ang)], np.float32)
    return out


class ChunkSet(torch.utils.data.Dataset):
    """Every observation of every episode, paired with another episode of the same
    procedure and level as its demonstration (as the harness pairs them)."""

    def __init__(self, eps: list[dict], horizon: int = ACTION_CHUNK, fixed_seed: int | None = None,
                 noise: float = 0.0, cfg: V2Config | None = None, final_repeat: int = 0,
                 occlude: float = 0.0, plan_partners: int = 8, plan_shift: float = 0.0):
        self.eps, self.h, self.noise, self.occlude = eps, horizon, noise, occlude
        self.cfg = cfg or V2Config()
        self.plan_shift = plan_shift
        self.pool: dict[tuple[str, str], list[int]] = {}
        for i, e in enumerate(eps):                         # only full expert episodes serve as demos
            if e.get("is_demo", True):
                self.pool.setdefault((e["procedure"], e["level"]), []).append(i)
        # v7: each episode gets a fixed set of demo partners, each with the plan aligned onto
        # this episode's first observation (DITTO's alignment, ~5 ms each, so precomputed)
        self.partners: list[list[tuple]] | None = None
        if self.cfg.use_plan:
            prng = random.Random(1234 if fixed_seed is None else fixed_seed)
            self.partners = []
            for i, e in enumerate(eps):
                cands = [j for j in self.pool.get((e["procedure"], e["level"]), []) if j != i] or [i]
                pick = prng.sample(cands, min(plan_partners, len(cands)))
                row = []
                for j in pick:
                    kp, kg, kc, err = plan_for_episode(eps[j], e["lm"][0])
                    fol = float(follow_share(kp, e["wp"], e["ee"]) >= FOLLOW_SHARE) if "wp" in e else 0.0
                    row.append((j, kp, kg, kc, err, fol))
                self.partners.append(row)
        # every observation, plus extra copies of the finished state so "done" is learned
        self.items = [(i, a) for i, e in enumerate(eps) for a in range(len(e["feat"]))]
        self.items += [(i, len(e["feat"]) - 1) for i, e in enumerate(eps) for _ in range(final_repeat)]
        rng = random.Random(fixed_seed) if fixed_seed is not None else None
        self.fixed = None if rng is None else [self._demo(i, rng) for i, _ in self.items]

    def _demo(self, i: int, rng) -> int:
        """Index of the demo partner: an episode index, or with plans, a slot in partners[i]."""
        if self.partners is not None:
            return rng.randrange(len(self.partners[i]))
        e = self.eps[i]
        cands = [j for j in self.pool.get((e["procedure"], e["level"]), []) if j != i]
        return rng.choice(cands) if cands else i

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        i, a = self.items[k]
        e = self.eps[i]
        pick = self.fixed[k] if self.fixed else self._demo(i, random)
        plan = None
        if self.partners is not None:
            j, *plan, follow = self.partners[i][pick]
            d = self.eps[j]
        else:
            d = self.eps[pick]
        n = len(e["nact"])
        chunk = np.zeros((self.h, ACTION_DIM), np.float32)
        seg = e["nact"][a:a + self.h]
        chunk[:len(seg)] = seg
        pad = np.arange(self.h) >= len(seg)                   # past the end = done
        prev = e["nact"][a - 1] if a > 0 else np.zeros(ACTION_DIM, np.float32)
        ee = e["ee"][a].copy()
        lm = (e["lm_seen"] if self.cfg.lm_memory else e["lm"])[a].copy()
        if self.occlude and self.cfg.lm_memory and random.random() < self.occlude:
            lm = occlude_one(e["lm_seen"], a, lm)
        if self.noise:
            ee = ee + np.random.normal(0, self.noise, ee.shape).astype(np.float32)
            lm[:, :3] += np.random.normal(0, self.noise, lm[:, :3].shape) * lm[:, 4:5]
        extra = {}
        if "wp" in e and self.cfg.labels == "distinct":
            s0 = int(e["seg"][a]) if a < n else len(e["dwp"])
            dw, dg = e["dwp"][s0:s0 + self.h], e["dg"][s0:s0 + self.h]
            wp = np.repeat(e["ee"][n][None], self.h, 0).astype(np.float32)   # masked past the end
            gc = np.zeros((self.h, 2), np.float32)
            wp[:len(dw)], gc[:len(dg)] = dw, dg
            pad = np.arange(self.h) >= len(dw)                # no targets left = done
            extra = {"wp": torch.from_numpy(wp), "gcmd": torch.from_numpy(gc)}
        elif "wp" in e:
            wp = np.zeros((self.h, 2, 3), np.float32)
            gc = np.zeros((self.h, 2), np.float32)
            wseg = e["wp"][a:a + self.h]
            wp[:len(wseg)] = wseg
            gc[:len(wseg)] = (e["actions"][a:a + self.h][:, [6, 13]] >= 0.5)
            if len(wseg) < self.h:                    # past the end: hold the last position
                wp[len(wseg):] = e["ee"][min(a + len(wseg), n)]
            extra = {"wp": torch.from_numpy(wp), "gcmd": torch.from_numpy(gc)}
        if self.cfg.use_hands:
            extra |= {"hand_tok": torch.from_numpy(d["hand_tok"]), "hand_mask": torch.from_numpy(d["hand_mask"])}
        if plan is not None:
            kp, kg, kc, err = plan
            if self.plan_shift and random.random() < self.plan_shift:
                kp = shift_plan(kp)
                follow = 0.0                      # a plan off the cloth must not be replayed
            tok, pmask = plan_tokens(kp, kg, kc, err, ee)
            extra |= {"plan_tok": torch.from_numpy(tok), "plan_mask": torch.from_numpy(pmask),
                      "follow": torch.tensor(follow, dtype=torch.float32)}
        cyc = e["cycles"][a] if self.cfg.use_progress else None
        return {
            **extra,
            "demo_feat": torch.from_numpy(d["demo_feat"]),
            "demo_lm": torch.from_numpy(d["demo_lm"].astype(np.float32)),
            "obs_feat": torch.from_numpy(e["feat"][a]),
            "t": torch.tensor([e["t"][a]], dtype=torch.float32),
            "proprio": torch.from_numpy(proprio(ee, e["grip"][a], prev, cyc)),
            "lm": torch.from_numpy(lm_features(lm, ee).astype(np.float32)),
            "actions": torch.from_numpy(chunk),
            "done": torch.from_numpy(pad.astype(np.float32)),
            "valid": torch.tensor(a < n),
        }


def loss_fn(head: ACTv2Head, b: dict, done_weight: float = 0.1,
            follow_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    if head.cfg.action_mode == "pointer":
        out, done = head(b)
        m = 1 - b["done"]                                                 # (B, H)
        pos = (out["target"] - b["wp"]).abs().sum(-1).mean(-1) / POS_SCALE   # (B, H), scaled metres
        l1 = (pos * m).sum() / m.sum().clamp(min=1)
        g = F.binary_cross_entropy_with_logits(out["grip"], b["gcmd"], reduction="none").mean(-1)
        gb = (g * m).sum() / m.sum().clamp(min=1)
        bce = F.binary_cross_entropy_with_logits(done, b["done"])
        loss = l1 + 0.5 * gb + done_weight * bce
        info = {"l1": l1.item(), "done_bce": bce.item(), "grip_bce": gb.item()}
        if head.cfg.follow:
            fb = F.binary_cross_entropy_with_logits(out["follow"], b["follow"])
            loss = loss + follow_weight * fb
            info |= {"follow_bce": fb.item(),
                     "follow_acc": ((out["follow"] > 0).float() == b["follow"]).float().mean().item()}
        return loss, info
    act, done = head(b)
    mask = (1 - b["done"]).unsqueeze(-1)
    l1 = (F.l1_loss(act, b["actions"], reduction="none") * mask).sum() / mask.sum().clamp(min=1) / ACTION_DIM
    bce = F.binary_cross_entropy_with_logits(done, b["done"])
    return l1 + done_weight * bce, {"l1": l1.item(), "done_bce": bce.item()}


# --- policy -----------------------------------------------------------------------

class ModelOneV2(ZeroUpdatePolicy):
    name = "m1_act_v2"

    def __init__(self, encoder: DemoEncoder, head: ACTv2Head, execute: int = 4,
                 done_threshold: float = 0.5, demo_mode: str = "correct", ensemble: float = 0.0,
                 snap: float = 0.0, gate: str = "replan", follow_threshold: float = 0.5):
        """``ensemble`` > 0 switches on ACT's temporal ensembling (Zhao et al. 2023): predict a
        chunk every step and act on the weighted mean of every stored prediction for the
        current step, weight exp(-ensemble * age) with the oldest prediction weighted most,
        as in ACT. Pointer mode only.

        ``snap`` > 0 (v7 decoding): when a hand's pointer puts at least this weight on one plan
        point, the hand targets that point exactly (no blend with neighbours, no offset), so a
        chosen stretch of the aligned demo path is replayed as precisely as DITTO replays it.

        v8 (``cfg.follow``): a learned switch decides whether the hands replay the aligned demo
        path exactly (DITTO's executor on the same plan) or the policy acts on its own. With
        ``gate="once"`` it decides at the first observation only; with ``"replan"`` it is asked
        again every ``execute`` steps while replaying, and once it lets go the policy acts on its
        own for the rest of the trial (the replay cannot be resumed from wherever the hands are).
        ``demo_mode="nofollow"`` keeps the plan as input but never replays (what the switch adds)."""
        if gate not in ("once", "replan"):
            raise ValueError("gate is 'once' or 'replan'")
        self.gate, self.follow_threshold = gate, follow_threshold
        from envs.cloth_env import GRIPPER_HOME
        self.encoder, self.head = encoder.eval(), head.eval()
        self.execute, self.done_threshold, self.demo_mode = execute, done_threshold, demo_mode
        self.ensemble, self.snap = ensemble, snap
        if ensemble and head.cfg.action_mode != "pointer":
            raise ValueError("temporal ensembling is implemented for pointer actions")
        self._home = GRIPPER_HOME.astype(np.float64)

    @property
    def device(self) -> torch.device:
        return next(self.head.parameters()).device

    def reset(self, demo: Demo) -> None:
        self.head.eval()
        with torch.no_grad():                                   # zero-update: no gradients anywhere
            feat = self.encoder.encode_frames(demo.frames).float()
        frame_lm = np.stack([landmark_array(f) for f in demo.frames])
        lm = demo_lm_features(frame_lm)
        tok, mask = np.zeros((2 * HAND_E, HAND_DIM), np.float32), np.zeros(2 * HAND_E, bool)
        if self.head.cfg.use_hands and demo.hands is not None:
            hl, hr = demo.hands["left"], demo.hands["right"]
            tok, mask = hand_tokens(np.asarray(hl.t), np.stack([hl.pos, hr.pos], 1),
                                    np.stack([hl.gripper, hr.gripper], 1),
                                    np.array([f.t for f in demo.frames]), frame_lm)
        self._demo = demo if self.head.cfg.use_plan and self.demo_mode in ("correct", "nofollow") else None
        self._replay = None                                     # v8: DITTO's executor on the same plan
        if self.head.cfg.follow and self.demo_mode == "correct" and demo.hands is not None:
            from ditto_baseline.policy import DittoBaseline
            self._replay = DittoBaseline(seed=0)
            self._replay.reset(demo)
        self._following: bool | None = None
        self._p_follow, self._since_gate, self._done = 0.0, 0, False
        self._plan: tuple[np.ndarray, ...] | None = None        # v7: aligned at the first observation
        if self.demo_mode == "none":                            # ablation: demo withheld
            feat, lm = torch.zeros_like(feat), np.zeros_like(lm)
            mask = np.zeros_like(mask)
        if self.head.cfg.use_hands and not mask.any():          # keep one (zero) token attendable
            mask[0] = True
        self._hand_tok = torch.from_numpy(tok).unsqueeze(0).to(self.device)
        self._hand_mask = torch.from_numpy(mask).unsqueeze(0).to(self.device)
        self._cycles = np.zeros(2, np.float32)
        self._seen: np.ndarray | None = None
        self._demo_feat = feat.unsqueeze(0).to(self.device)
        self._demo_lm = torch.from_numpy(lm.astype(np.float32)).unsqueeze(0).to(self.device)
        self._ee, self._grip = self._home.copy(), np.zeros(2, np.float32)
        self._prev = np.zeros(ACTION_DIM, np.float32)
        self._queue: deque[np.ndarray] = deque()
        self._chunks: deque[tuple[int, list]] = deque()          # (step predicted at, chunk), for ensembling
        self._step = 0
        self._since_plan = 0

    def _predict(self, obs: Obs):
        lm = landmark_array(obs)
        if self.head.cfg.lm_memory:                             # hidden landmarks: last seen position
            if self._seen is None:
                self._seen = lm[:, :3].copy()
            vis = lm[:, 3] > 0.5
            self._seen[vis] = lm[vis, :3]
            lm[:, :3] = self._seen
        cyc = self._cycles if self.head.cfg.use_progress else None
        b = {
            "demo_feat": self._demo_feat, "demo_lm": self._demo_lm,
            "obs_feat": self.encoder.encode_obs(obs).float().unsqueeze(0).to(self.device),
            "t": torch.tensor([[obs.t]], dtype=torch.float32, device=self.device),
            "proprio": torch.from_numpy(proprio(self._ee.astype(np.float32), self._grip, self._prev, cyc)
                                        ).unsqueeze(0).to(self.device),
            "lm": torch.from_numpy(lm_features(lm, self._ee.astype(np.float32)).astype(np.float32)).unsqueeze(0).to(self.device),
        }
        if self.head.cfg.use_hands:
            b |= {"hand_tok": self._hand_tok, "hand_mask": self._hand_mask}
        if self.head.cfg.use_plan:
            if self._plan is None:                              # once per trial, like DITTO's plan
                self._plan = (plan_for_trial(self._demo, obs) if self._demo is not None and
                              self._demo.hands is not None else
                              (np.zeros((0, 2, 3)), np.zeros((0, 2)), np.zeros(0, bool), float("nan")))
            tok, pmask = plan_tokens(*self._plan, self._ee.astype(np.float32))
            b |= {"plan_tok": torch.from_numpy(tok).unsqueeze(0).to(self.device),
                  "plan_mask": torch.from_numpy(pmask).unsqueeze(0).to(self.device)}
        with torch.no_grad():
            act, done = self.head(b)
        p_done = float(torch.sigmoid(done[0, 0]))
        if self.head.cfg.follow:
            self._p_follow = float(torch.sigmoid(act["follow"][0]))
        if self.head.cfg.action_mode == "pointer":
            tg = act["target"][0].cpu().numpy()                          # (H, 2, 3)
            gp = torch.sigmoid(act["grip"][0]).cpu().numpy()              # (H, 2)
            if self.snap and self.head.cfg.use_plan and len(self._plan[0]):
                w = act["weights"][0].cpu().numpy()                       # (H, 2, k)
                kp = self._plan[0]
                top = w.argmax(-1)                                        # (H, 2)
                for j in range(len(tg)):
                    for h in range(2):
                        i = top[j, h] - N_LM
                        if 0 <= i < len(kp) and w[j, h, top[j, h]] >= self.snap:
                            tg[j, h] = kp[i, h]
            return [(tg[j], gp[j]) for j in range(len(tg))], p_done
        return list(act[0].cpu().numpy()), p_done

    def _to_action(self, item) -> tuple[Action, np.ndarray]:
        if self.head.cfg.action_mode != "pointer":
            return vec_to_action(item), np.asarray(item, np.float32)
        from envs.cloth_env import bimanual
        target, gp = item
        d = target - self._ee
        n = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.where(n > MAX_D_POS, d * (MAX_D_POS / np.maximum(n, 1e-9)), d)
        a = bimanual(d, (gp >= 0.5).astype(float))
        v = np.concatenate([a.d_pos, a.d_rot, [a.gripper], a.right_d_pos, a.right_d_rot, [a.right_gripper]])
        return a, (v / _SCALE).astype(np.float32)

    def _ensembled(self, obs: Obs):
        chunk, p_done = self._predict(obs)
        if p_done > self.done_threshold:
            return None
        self._chunks.append((self._step, chunk))
        while self._chunks and self._step - self._chunks[0][0] >= len(chunk):
            self._chunks.popleft()
        tg, gp, ws = [], [], []
        for t0, c in self._chunks:                               # oldest first
            age = self._step - t0
            tg.append(c[age][0])
            gp.append(c[age][1])
            ws.append(np.exp(-self.ensemble * (len(ws))))
        w = np.asarray(ws)[:, None] / np.sum(ws)
        return (np.sum(np.stack(tg) * w[:, :, None], 0), np.sum(np.stack(gp) * w, 0))

    def _observe(self, obs: Obs) -> None:
        """Keep the landmark memory current on every step, planned or not."""
        if self.head.cfg.lm_memory:
            lm = landmark_array(obs)
            if self._seen is None:
                self._seen = lm[:, :3].copy()
            vis = lm[:, 3] > 0.5
            self._seen[vis] = lm[vis, :3]

    def _commit(self, action: Action, v: np.ndarray) -> Action:
        self._ee = advance_ee(self._ee, action)
        grip = np.array([action.gripper >= 0.5, action.right_gripper >= 0.5], np.float32)
        self._cycles += (self._grip > 0.5) & (grip < 0.5)        # a hand just released
        self._grip, self._prev = grip, v.astype(np.float32)
        return action

    def _act_distinct(self, obs: Obs) -> Action | None:
        """Pursue each predicted waypoint until this step reaches it (the expert's own
        controller); re-plan every ``execute`` steps or when the targets run out."""
        self._observe(obs)
        if not self._queue or self._since_plan >= self.execute:
            chunk, p_done = self._predict(obs)
            if p_done > self.done_threshold:
                return None
            self._queue, self._since_plan = deque(chunk), 0
        # like the expert: a target already within 1 mm is done without a step, unless it
        # changes a gripper (a grasp or release happens where the hand already is)
        while (len(self._queue) > 1 and np.linalg.norm(self._queue[0][0] - self._ee, axis=1).max() <= 1e-3
               and ((self._queue[0][1] >= 0.5) == (self._grip > 0.5)).all()):
            self._queue.popleft()
        from envs.cloth_env import WORKSPACE_HI, WORKSPACE_LO
        target, gp = self._queue[0]
        target = np.clip(target, WORKSPACE_LO, WORKSPACE_HI)
        if np.linalg.norm(target - self._ee, axis=1).max() <= MAX_D_POS + 1e-9:
            self._queue.popleft()                                 # reached on this step
        self._since_plan += 1
        return self._commit(*self._to_action((target, gp)))

    def _replay_step(self, obs: Obs) -> Action | None:
        """v8: while the switch says follow, the next step of the exact replay (DITTO's own
        executor); afterwards the policy's own state (grippers, progress, previous action, landmark
        memory) is kept current so it can take over at any step."""
        if self._following is None or (self.gate == "replan" and self._since_gate >= self.execute):
            self._predict(obs)                                    # also aligns the plan on the first call
            decide = self._p_follow >= self.follow_threshold
            self._following = decide if self._following is None else (self._following and decide)
            self._since_gate = 0
        if not self._following:
            return None
        a = self._replay.act(obs)
        if a is None:                                             # the replay is finished: stop, as DITTO does
            self._done = True
            return None
        self._observe(obs)
        self._since_gate += 1
        v = np.concatenate([a.d_pos, a.d_rot, [a.gripper], a.right_d_pos, a.right_d_rot, [a.right_gripper]])
        return self._commit(a, (v / _SCALE).astype(np.float32))

    def act(self, obs: Obs) -> Action | None:
        if self._replay is not None and self._following is not False:
            if self._done:
                return None
            a = self._replay_step(obs)
            if a is not None or self._done:
                return a
        if self.head.cfg.labels == "distinct" and not self.ensemble:
            return self._act_distinct(obs)
        if self.ensemble:
            item = self._ensembled(obs)
            self._step += 1
            if item is None:
                return None
            action, v = self._to_action(item)
            self._ee = advance_ee(self._ee, action)
            grip = np.array([action.gripper >= 0.5, action.right_gripper >= 0.5], np.float32)
            self._cycles += (self._grip > 0.5) & (grip < 0.5)
            self._grip, self._prev = grip, v.astype(np.float32)
            return action
        if self.head.cfg.lm_memory and self._queue:             # keep the landmark memory current
            lm = landmark_array(obs)
            if self._seen is None:
                self._seen = lm[:, :3].copy()
            vis = lm[:, 3] > 0.5
            self._seen[vis] = lm[vis, :3]
        if not self._queue:
            chunk, p_done = self._predict(obs)
            if p_done > self.done_threshold:
                return None
            self._queue.extend(chunk[:self.execute])
        action, v = self._to_action(self._queue.popleft())
        self._ee = advance_ee(self._ee, action)
        grip = np.array([action.gripper >= 0.5, action.right_gripper >= 0.5], np.float32)
        self._cycles += (self._grip > 0.5) & (grip < 0.5)        # a hand just released
        self._grip = grip
        self._prev = v.astype(np.float32)
        return action


def load_v2(ckpt_path: str, device: str = "cpu", **kw) -> ModelOneV2:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    head = ACTv2Head(V2Config(**ck["cfg"]))
    head.load_state_dict(ck["model"])
    enc = DemoEncoder("resnet18", pretrained=True)
    return ModelOneV2(enc.to(device), head.to(device), **{**ck.get("policy", {}), **kw})


# --- training ---------------------------------------------------------------------

def train(args) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device if args.device != "auto" else
                       ("cuda" if torch.cuda.is_available() else "cpu"))
    val_seeds = set(range(args.val_from, args.val_from + args.val_n))
    procs = set(args.procedures) if args.procedures else None
    all_eps = load_episodes(args.data, procedures=procs)
    tr = [e for e in all_eps if e["seed"] not in val_seeds]
    va = [e for e in all_eps if e["seed"] in val_seeds]
    print(f"train {len(tr)} eps / val {len(va)} eps | procedures {sorted({e['procedure'] for e in all_eps})}",
          flush=True)
    cfg = V2Config(use_landmarks=not args.no_landmarks, use_prev=not args.no_prev, action_mode=args.action_mode,
                   d_model=args.d_model, layers=args.layers, lm_memory=not args.no_lm_memory,
                   use_progress=not args.no_progress, use_hands=args.use_hands, labels=args.labels,
                   use_plan=args.use_plan or args.follow, follow=args.follow)
    va = [e for e in va if e.get("is_demo", True)]          # validate on clean expert episodes only
    t_plan = time.time()
    tr_ds = ChunkSet(tr, noise=args.noise, cfg=cfg, final_repeat=args.final_repeat, occlude=args.occlude_aug,
                     plan_partners=args.plan_partners, plan_shift=args.plan_shift_aug)
    va_ds = ChunkSet(va, fixed_seed=0, cfg=cfg, plan_partners=args.plan_partners)
    if cfg.use_plan:
        print(f"aligned {sum(len(p) for p in tr_ds.partners) + sum(len(p) for p in va_ds.partners)} "
              f"demo plans in {time.time() - t_plan:.0f}s", flush=True)
    tl = torch.utils.data.DataLoader(tr_ds, args.batch_size, shuffle=True, num_workers=args.loader_workers,
                                     drop_last=True, persistent_workers=args.loader_workers > 0,
                                     pin_memory=dev.type == "cuda", worker_init_fn=_seed_worker)
    vl = torch.utils.data.DataLoader(va_ds, 512, shuffle=False, num_workers=0)

    head = ACTv2Head(cfg).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    total = args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, log = float("inf"), []
    for ep in range(args.epochs):
        head.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}
            loss, _ = loss_fn(head, b, args.done_weight, args.follow_weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        head.eval()
        vs = {"l1": 0.0, "done_bce": 0.0} | ({"follow_bce": 0.0, "follow_acc": 0.0} if cfg.follow else {})
        vn = 0
        with torch.no_grad():
            for b in vl:
                b = {k: v.to(dev) for k, v in b.items()}
                _, m = loss_fn(head, b, args.done_weight, args.follow_weight)
                for k in vs:
                    vs[k] += m[k] * len(b["t"])
                vn += len(b["t"])
        vs = {k: v / max(vn, 1) for k, v in vs.items()}
        row = {"epoch": ep, "train_loss": tot / max(n, 1), **{f"val_{k}": v for k, v in vs.items()},
               "sec": time.time() - t0}
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        ck = {"cfg": asdict(cfg), "model": head.state_dict(), "args": vars(args) | {"data": [str(d) for d in args.data]},
              "policy": {"execute": args.execute}, "epoch": ep, "val": vs}
        torch.save(ck, out / "last.pt")
        if vs["l1"] < best:
            best = vs["l1"]
            torch.save(ck, out / "best.pt")
    (out / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    return out / "best.pt"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train Model 1 v2 on grid expert episodes.")
    p.add_argument("--data", type=Path, nargs="+", required=True, help="one or more episode folders")
    p.add_argument("--out", required=True)
    p.add_argument("--procedures", nargs="+", default=None, help="train on a subset (leave-one-out)")
    p.add_argument("--val-from", type=int, default=125)
    p.add_argument("--val-n", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--noise", type=float, default=0.005, help="metres of proprio/landmark noise")
    p.add_argument("--execute", type=int, default=4)
    p.add_argument("--no-landmarks", action="store_true")
    p.add_argument("--no-prev", action="store_true", help="do not feed the previous action back in")
    p.add_argument("--action-mode", default="pointer", choices=["delta", "pointer"])
    p.add_argument("--no-lm-memory", action="store_true", help="read simulator truth for hidden landmarks")
    p.add_argument("--no-progress", action="store_true", help="drop the per-hand release counter")
    p.add_argument("--use-hands", action="store_true", help="variant: read Demo.hands grasp/release events")
    p.add_argument("--labels", default="step", choices=["step", "distinct"],
                   help="pointer targets per future step, or the next distinct waypoints")
    p.add_argument("--occlude-aug", type=float, default=0.0,
                   help="share of training samples with one landmark hidden and held at its last seen position")
    p.add_argument("--use-plan", action="store_true",
                   help="v7: the demo hand path aligned onto the live scene as pointer targets (reads Demo.hands)")
    p.add_argument("--plan-partners", type=int, default=8, help="demo partners (with aligned plans) per episode")
    p.add_argument("--follow", action="store_true",
                   help="v8: learn a switch between replaying the aligned demo path and acting on its own "
                        "(implies --use-plan)")
    p.add_argument("--follow-weight", type=float, default=1.0)
    p.add_argument("--plan-shift-aug", type=float, default=0.0,
                   help="share of training samples whose plan is moved 2-6 cm off the cloth")
    p.add_argument("--done-weight", type=float, default=1.0)
    p.add_argument("--final-repeat", type=int, default=8, help="extra copies of each episode's final state")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--loader-workers", type=int, default=0, help="DataLoader worker processes (GPU runs)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
