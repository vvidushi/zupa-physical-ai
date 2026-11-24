"""Label every grasp of a Flat'n'Fold take: side in, half fold, sideways fold, or not a fold (step 4c).

Each grasp after the shake-out is mapped onto the shirt in the simulator (mapping.py)
and read in its body frame, normalised so the body spans a, b in [-0.5, 0.5]
(a: left -> right, b: hem -> collar):

  side_in_L / side_in_R   one hand, starts out on that side, ends nearer the middle
  half                    both hands, start low (hem side), end high (collar side)
  sideways                both hands, start on one side, end on the other
  drop:tiny               no hand moved more than TINY_M (smoothing, patting)
  drop:off_shirt          a hand starts or ends well off the shirt (sliding it away)
  drop:other              anything else

    python ditto_baseline/flatnfold/segments.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ditto_baseline.flatnfold.landmarks import RAW, load, take_landmarks
from ditto_baseline.flatnfold.mapping import fingertips, make_mapping, sim_scene, tracker_offsets
from zupa.envs import make_env

TINY_M = 0.04
OFF_A, OFF_B = 1.3, 0.9          # |a| / |b| beyond these (body-normalised) is off the shirt
SIDE_START = 0.25                # a one-hand side-in starts at least this far out
INWARD = 0.15                    # ... and ends at least this much nearer the middle
TRAVEL = 0.3                     # a two-hand fold moves the hands at least this far (normalised)


@dataclass
class Grasp:
    start: int                    # frame index in the take
    end: int
    hands: str                    # "L", "R" or "L+R"
    label: str
    paths: dict[str, np.ndarray]  # hand -> (K, 3) mapped fingertip path in simulator world


def label(hands: str, ab0: dict[str, np.ndarray], ab1: dict[str, np.ndarray], moved: float) -> str:
    if moved < TINY_M:
        return "drop:tiny"
    for ab in (*ab0.values(), *ab1.values()):
        if abs(ab[0]) > OFF_A or abs(ab[1]) > OFF_B:
            return "drop:off_shirt"
    if hands != "L+R":
        (a0, _), (a1, _) = next(iter(ab0.values())), next(iter(ab1.values()))
        if abs(a0) > SIDE_START and abs(a1) < abs(a0) - INWARD:
            return "side_in_L" if a0 < 0 else "side_in_R"
        return "drop:other"
    s, e = np.mean(list(ab0.values()), axis=0), np.mean(list(ab1.values()), axis=0)
    if s[1] < -0.2 and e[1] - s[1] > TRAVEL:
        return "half"
    if abs(e[0] - s[0]) > TRAVEL and np.sign(s[0]) != np.sign(e[0]):
        return "sideways"
    return "drop:other"


def take_grasps(take: str, sim_landmarks: dict[str, np.ndarray], offsets: dict) -> list[Grasp]:
    hum = take_landmarks(take)
    m = make_mapping(hum, sim_landmarks)
    td = load(take)
    tips = fingertips(take, offsets)
    sb = m.sim
    out = []
    for a, b, hs in td.events:
        if a <= td.events[0][1]:                      # the shake-out
            continue
        paths, ab0, ab1 = {}, {}, {}
        for h in ("left", "right"):
            if h[0].upper() in hs:
                p = m(tips[h][a:b])
                paths[h] = p
                ab0[h] = sb.local(p[0]) / [sb.width, sb.height]
                ab1[h] = sb.local(p[-1]) / [sb.width, sb.height]
        moved = max(np.linalg.norm(p[-1, :2] - p[0, :2]) for p in paths.values())
        out.append(Grasp(a, b, hs, label(hs, ab0, ab1, moved), paths))
    return out


def main() -> None:
    env = make_env("grid")
    _, sim_lm = sim_scene(env)
    env.close()
    offsets = tracker_offsets()
    takes = [t for t in sorted(p.name for p in (RAW / "human_sstshirt").iterdir() if p.is_dir())
             if take_landmarks(t)["usable"]]
    for take in takes:
        gs = take_grasps(take, sim_lm, offsets)
        kept = [g.label for g in gs if not g.label.startswith("drop")]
        ok = ("side_in_L" in kept and "side_in_R" in kept and kept.count("half") == 1
              and kept.count("sideways") == 1 and kept.index("half") < kept.index("sideways"))
        print(f"\n{take.replace('z2_daily_sstshirt_', '')}: {'fits' if ok else 'DOES NOT FIT'} side-in / half / sideways")
        t = load(take).track["t"]
        for g in gs:
            moves = ", ".join(f"{h[0].upper()} {np.linalg.norm(p[-1, :2] - p[0, :2]):.2f} m" for h, p in g.paths.items())
            print(f"  {t[g.start]:5.1f}-{t[g.end - 1]:5.1f}s {g.hands:3s} {g.label:15s} ({moves})")


if __name__ == "__main__":
    main()
