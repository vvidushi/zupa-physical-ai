"""Do the human-demo additions change DITTO on simulator demos? Compare, move for move, the current
DittoBaseline with the original plan (one waypoint per recorded step: no shake-out skip, no grip split,
no grasp lowering, no thinning) on every scene of steps 1-4: 7 dev procedures x L0-L3 x seeds 0-2.
DITTO is open loop, so its moves depend only on the demo and the first observation: equal moves here
mean equal results in every earlier run, perturbed or not."""

from pathlib import Path

import numpy as np
from envs import make_env
from envs.cloth_env import hands
from envs.scripted import record_demo
from interfaces.loaders import dev_procedures

from ditto_baseline.geometry import warp
from ditto_baseline.policy import (
    GRIP_CLOSED,
    DittoBaseline,
    make_policy,
    make_policy_no_align,
    make_policy_scale,
)

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"


class Original(DittoBaseline):
    """The plan as it was for steps 1-4."""

    def reset(self, demo):
        super().reset(demo)
        left, right = demo.hands["left"], demo.hands["right"]
        self._pos = np.stack([left.pos, right.pos], axis=1).astype(float)
        self._grip = np.stack([left.gripper, right.gripper], axis=1).astype(float)

    def _plan(self, obs):
        if self.align:
            self.alignment = self._align(obs)
        r, t = self.alignment
        pos = warp(self._pos.reshape(-1, 3), r, t).reshape(self._pos.shape)
        pos[..., 2] = self._pos[..., 2]
        return [(pos[i], np.clip(self._grip[i], 0.0, 1.0)) for i in range(1, len(pos))]


def moves(pol, demo, obs):
    pol.reset(demo)
    out = []
    while (a := pol.act(obs)) is not None:
        d, _, g = hands(a)
        out.append(np.r_[d.ravel(), g])
    return np.array(out)


env = make_env("grid")
n, diff, max_z, grasp_z, skipped = 0, [], 0.0, 0.0, 0
for pid in dev_procedures():
    for level in ("L0", "L1", "L2", "L3"):
        for seed in (0, 1, 2):
            demo = record_demo(env, pid, level, seed + 1000)
            obs = env.reset(procedure_id=pid, level=level, seed=seed)
            pos = np.stack([demo.hands[h].pos for h in ("left", "right")], axis=1)
            closed = (
                np.stack([demo.hands[h].gripper for h in ("left", "right")], axis=1) >= GRIP_CLOSED
            )
            max_z = max(max_z, float(pos[..., 2].max()))
            onset = np.zeros_like(closed)
            onset[1:] = closed[1:] & ~closed[:-1]
            if onset.any():
                grasp_z = max(grasp_z, float(pos[..., 2][onset].max()))
            for make, kw in (
                (make_policy, {}),
                (make_policy_scale, {"scale": True}),
                (make_policy_no_align, {"align": False}),
            ):
                new, old = make(seed), Original(seed=seed, **kw)
                a, b = moves(new, demo, obs), moves(old, demo, obs)
                skipped += new.points_skipped > 0
                n += 1
                if a.shape != b.shape or not np.array_equal(a, b):
                    diff.append(f"{pid} {level} seed {seed} {new.name}: {len(a)} vs {len(b)} moves")
env.close()
print(
    f"{n} plans compared (7 procedures x 4 levels x 3 seeds x 3 versions); different: {len(diff)}; "
    f"shake-out skip fired: {skipped}"
)
print(
    f"highest hand in any simulator demo: {max_z:.3f} m (shake-out threshold 0.30); "
    f"highest grasp: {grasp_z:.4f} m (lowering threshold 0.01)"
)
for d in diff[:20]:
    print("  ", d)
