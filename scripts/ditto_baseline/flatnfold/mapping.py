"""Map a Flat'n'Fold human take into the simulator's table frame (step 3 of the plan).

Two pieces:
  1. fingertips: the trackers sit on the back of the hand. Flat'n'Fold's own grasp
     points (combined_all_gripper_changes.csv) sit at a fixed offset in each tracker's
     local frame (measured on the 1206 sstshirt grasps: ~0.116 m, spread ~1 cm), so
     every tracker sample is moved to the pinch point with that offset.
  2. body-frame mapping: the flat shirt's body (hem corners + shoulders) is matched to
     the body of the shirt in the simulator, with separate width and height scales
     (real shirts are 1.1-1.6x wider than the simulator shirt). Height above the table
     is scaled by the mean of the two.

The simulator side uses only the scene's landmarks (the known garment setup), never
cloth particles, so the mapping is the same "calibrated frame mapping" any condition
would get (ZUPA_System_Architecture.md section 7).

    python ditto_baseline/flatnfold/mapping.py [--out DIR]
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ditto_baseline.flatnfold.landmarks import RAW, load, take_landmarks
from zupa.envs import make_env

GRASP_CSV = RAW / "grasp_point_csv" / "grasp_point" / "combined_all_gripper_changes.csv"
PROCEDURE = "fold_tshirt_basic"


# --- 1. fingertips -------------------------------------------------------------------

def tracker_offsets(csv: Path = GRASP_CSV) -> dict[str, np.ndarray]:
    """Mean grasp-point offset in each tracker's local frame, from Flat'n'Fold's annotations."""
    g = pd.read_csv(csv)
    g = g[g["subname"].str.contains("sstshirt")]
    out = {}
    for h in ("left", "right"):
        rows = g[g[f"grasp_pos_{h}"].apply(lambda s: isinstance(s, str))]
        loc = []
        for _, r in rows.iterrows():
            p, o = ast.literal_eval(r[f"original_pos_{h}"]), ast.literal_eval(r[f"original_ori_{h}"])
            rot = Rotation.from_quat([o["x"], o["y"], o["z"], o["w"]])
            loc.append(rot.inv().apply(np.array(ast.literal_eval(r[f"grasp_pos_{h}"]))
                                       - np.array([p["x"], p["y"], p["z"]])))
        out[h] = np.mean(loc, axis=0)
    return out


def fingertips(take: str, offsets: dict[str, np.ndarray], raw: Path = RAW) -> dict[str, np.ndarray]:
    """Pinch-point track of each hand, (T, 3), same frame as the trackers and scans."""
    df = pd.read_csv(raw / "human_sstshirt" / take / "bag" / "tracker_total_zed_modified.csv")
    out = {}
    for h in ("left", "right"):
        pos = np.array([[(d := ast.literal_eval(s))["x"], d["y"], d["z"]] for s in df[f"{h}_pos"]])
        quat = np.array([[(d := ast.literal_eval(s))["x"], d["y"], d["z"], d["w"]] for s in df[f"{h}_ori"]])
        out[h] = pos + Rotation.from_quat(quat).apply(offsets[h])
    return out


# --- 2. body frames ------------------------------------------------------------------

@dataclass
class BodyFrame:
    """2-D body frame on the table: origin at the body centre, u to the right, v to the collar."""
    origin: np.ndarray    # (2,)
    u: np.ndarray         # (2,) unit
    v: np.ndarray         # (2,) unit, u rotated +90 degrees
    width: float          # hem corner to hem corner, along u
    height: float         # hem midpoint to collar, along v

    @classmethod
    def from_landmarks(cls, lm: dict[str, np.ndarray]) -> BodyFrame:
        p = {k: np.asarray(x, float)[:2] for k, x in lm.items()}
        u = (p["hem_R"] - p["hem_L"]) + (p["shoulder_R"] - p["shoulder_L"])
        u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        if (p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v < 0:
            raise ValueError("collar is not on the +v side: the landmarks are mirrored")
        origin = (p["hem_L"] + p["hem_R"] + p["shoulder_L"] + p["shoulder_R"]) / 4
        return cls(origin, u, v, float((p["hem_R"] - p["hem_L"]) @ u),
                   float((p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v))

    def local(self, xy: np.ndarray) -> np.ndarray:
        d = np.asarray(xy)[..., :2] - self.origin
        return np.stack([d @ self.u, d @ self.v], axis=-1)

    def world(self, ab: np.ndarray) -> np.ndarray:
        ab = np.asarray(ab)
        return self.origin + ab[..., :1] * self.u + ab[..., 1:2] * self.v


@dataclass
class TakeMapping:
    """Human tracker/scan frame -> simulator world frame, for one take onto one scene."""
    shirt: object          # landmarks.ShirtFrame of the human flat scan (table plane, n up)
    human: BodyFrame       # in shirt-frame (u, v) coordinates
    sim: BodyFrame         # in simulator world (x, y)
    scale: np.ndarray      # (3,) width, height, lift

    def __call__(self, x: np.ndarray) -> np.ndarray:
        q = self.shirt.to_shirt(x)                                    # (..., 3): u, v, n (n = height)
        ab = self.human.local(q) * self.scale[:2]
        out = np.empty(q.shape)
        out[..., :2] = self.sim.world(ab)
        out[..., 2] = q[..., 2] * self.scale[2]
        return out


def make_mapping(human: dict, sim_landmarks: dict[str, np.ndarray]) -> TakeMapping:
    """``human`` is a ``landmarks.take_landmarks`` result; ``sim_landmarks`` the scene's landmark xyz."""
    hb = BodyFrame.from_landmarks(human["lm_shirt"])
    sb = BodyFrame.from_landmarks(sim_landmarks)
    s = np.array([sb.width / hb.width, sb.height / hb.height])
    return TakeMapping(human["frame"], hb, sb, np.r_[s, s.mean()])


def sim_scene(env, level: str = "L0", seed: int = 0):
    obs = env.reset(procedure_id=PROCEDURE, level=level, seed=seed)
    return obs, {k: lm.xyz.copy() for k, lm in obs.landmarks.items()}


# --- check ---------------------------------------------------------------------------

def check(takes: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = make_env("grid")
    _, sim_lm = sim_scene(env)
    cloth = env.sim.positions()
    offsets = tracker_offsets()
    print("fingertip offset in tracker frame (m):",
          {h: np.round(o, 3).tolist() for h, o in offsets.items()})

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    rows = []
    for ax, take in zip(axes.ravel(), takes):
        hum = take_landmarks(take)
        m = make_mapping(hum, sim_lm)
        td = load(take)
        tips = fingertips(take, offsets)
        # landmark residual after mapping (named points, visible on both)
        res = {k: float(np.linalg.norm(m(hum["lm_world"][k])[:2] - sim_lm[k][:2]))
               for k in sim_lm if k in hum["lm_world"] and hum["visible"][k]}
        # fingertip height at grasp onsets after the shake-out (pinch should be at the table)
        opening_end = td.events[0][1]
        grab_z = [m(tips[h][a])[2] for a, _, hs in td.events if a > opening_end
                  for h in ("left", "right") if h[0].upper() in hs]
        rows.append((take, m.scale, res, grab_z))

        ax.scatter(cloth[:, 0], cloth[:, 1], s=1, c="#e8b4b4")
        for k, p in sim_lm.items():
            ax.scatter(*p[:2], s=25, c="k")
        for k, p in hum["lm_world"].items():
            if hum["visible"][k]:
                ax.scatter(*m(p)[:2], s=30, facecolors="none", edgecolors="purple")
        colors = plt.cm.tab10(np.arange(10))
        for i, (a, b, hs) in enumerate([e for e in td.events if e[0] > opening_end]):
            for h in ("left", "right"):
                if h[0].upper() in hs:
                    path = m(tips[h][a:b])
                    ax.plot(path[:, 0], path[:, 1], "-", c=colors[i], lw=1.5)
                    ax.scatter(*path[0, :2], c=[colors[i]], marker="o", s=30)
                    ax.scatter(*path[-1, :2], c=[colors[i]], marker="x", s=40)
            ax.annotate(f"{i + 1}:{hs}", m(tips["left" if "L" in hs else "right"][a])[:2],
                        fontsize=7, color=colors[i])
        ax.set_title(f"{take.replace('z2_daily_sstshirt_', '')}  scale w {m.scale[0]:.2f} h {m.scale[1]:.2f}  "
                     f"landmark err {np.mean(list(res.values())) * 100:.1f} cm", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(-0.45, 0.45)
    fig.suptitle("Human fingertip paths mapped onto the shirt in the simulator (L0). "
                 "o = grab, x = release; black = simulator landmarks, purple = mapped human landmarks")
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "mapping.png", dpi=80)
    env.close()

    for take, s, res, gz in rows:
        worst = max(res, key=res.get)
        print(f"{take.replace('z2_daily_sstshirt_', ''):9s} scale w {s[0]:.2f} h {s[1]:.2f} | "
              f"landmark err mean {np.mean(list(res.values())) * 100:.1f} cm, worst {worst} "
              f"{res[worst] * 100:.1f} cm | fingertip height at grab {np.median(gz) * 100:.1f} cm "
              f"(range {min(gz) * 100:.1f} to {max(gz) * 100:.1f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/flatnfold"))
    args = ap.parse_args()
    takes = [t for t in sorted(p.name for p in (RAW / "human_sstshirt").iterdir() if p.is_dir())
             if take_landmarks(t)["usable"]]
    check(takes, args.out)
    print(f"wrote {args.out}/figures/mapping.png")


if __name__ == "__main__":
    main()
