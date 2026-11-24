"""Two-hand DITTO on Flat'n'Fold human demos, scored in the two-gripper grid simulator (step 5).

Own experiment (298-81), not part of the official five-way comparison (that uses one
gripper and the frozen procedures).

Every human move after the shake-out is used, however many steps the human took.
  demo     the human take mapped onto a reference shirt in the simulator (mapping.py):
           the flat shirt's named landmarks + both fingertip tracks and grasp states
  target   the same moves replayed on the test shirt with the TRUE placement
           (similarity fit to the scene's ground-truth landmarks: evaluator side)
  ditto    the same moves replayed with DITTO's OWN estimate: RANSAC yaw + translation
           from the demo landmarks to the landmarks it sees (no scale, as in the paper)
  none     the moves replayed with no alignment at all (lower bound)
Success, IoU and landmark error are zupa.eval.metrics against the target.

    python ditto_baseline/flatnfold/replay.py [--quick] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ditto_baseline.flatnfold.landmarks import RAW, load, take_landmarks
from ditto_baseline.flatnfold.mapping import fingertips, make_mapping, sim_scene, tracker_offsets
from ditto_baseline.flatnfold.two_hand import PROCEDURE, TwoHandEnv, TwoHandRunner, Waypoint
from zupa.eval.metrics import FoldTemplate, mask_iou, max_landmark_error, success
from zupa.interfaces.schema import Level, Obs
from zupa.models.ditto.geometry import ransac_rigid, warp

REF_SCENE = ("L0", 1000)    # reference shirt the human is mapped onto (never a test scene, as in Gate 1)
STRIDE = 2                  # replay every 2nd human frame (~7 Hz); grasp/release frames are always kept
GRASP_Z = 0.005             # close at table height, as DittoBaseline does
MIN_Z = 0.005
MAX_STEPS = 4000
SNAP_INSET = 0.01           # a snapped grasp lands at least this far inside the shirt's outline
SNAP_MAX_Z = 0.03           # never descend to a grasp higher than this

Transform = Callable[[np.ndarray], np.ndarray]


class GraspPoint(np.ndarray):
    """Marks a waypoint where a hand descends to grasp; run_replay snaps it onto the cloth."""


def cloth_points(obs: Obs, inset: float = SNAP_INSET, cam: str = "cam_top") -> np.ndarray:
    """World points of the shirt seen from ``cam`` (its mask back-projected with depth), at least
    ``inset`` inside the outline. Uses only Obs, so a policy may call it."""
    from scipy.ndimage import binary_erosion
    K, T, depth = obs.cam_K[cam], obs.cam_T[cam], obs.depth[cam]
    mask = obs.garment_mask.astype(bool)
    if not mask.any():
        return np.zeros((0, 3))
    px = float(np.median(depth[mask])) / K[0, 0]                 # metres per pixel on the cloth
    core = binary_erosion(mask, iterations=max(1, round(inset / px)))
    if core.any():
        mask = core
    v, u = np.nonzero(mask)
    rays = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]).astype(float)
    cam_pts = rays * depth[v, u]
    return (T[:3, :3] @ cam_pts).T + T[:3, 3]


def snap(target: np.ndarray, obs: Obs) -> np.ndarray:
    """The nearest seen cloth point to a planned grasp (DITTO's pipeline also places its grasp with
    a grasp detector rather than at the raw transferred point)."""
    pts = cloth_points(obs)
    if not len(pts):
        return np.asarray(target, float).copy()
    p = pts[np.argmin(np.linalg.norm(pts[:, :2] - np.asarray(target)[:2], axis=1))]
    return np.r_[p[:2], np.clip(p[2], GRASP_Z, SNAP_MAX_Z)]


# --- the human demo ------------------------------------------------------------------

@dataclass
class HumanDemo:
    take: str
    landmarks: dict[str, np.ndarray]     # reference-scene world frame
    visible: dict[str, bool]
    pos: np.ndarray                      # (2, K, 3) left / right fingertip, reference-scene world frame
    grip: np.ndarray                     # (2, K) 0 open / 1 closed
    n_grasps: int


def human_demo(take: str, ref_lm: dict[str, np.ndarray], offsets: dict) -> HumanDemo:
    hum = take_landmarks(take)
    m = make_mapping(hum, ref_lm)
    td = load(take)
    tips = fingertips(take, offsets)
    first_end = td.events[0][1]
    shake_end = max(b for a, b, _ in td.events if a < first_end)     # both hands done shaking out
    pos = np.stack([m(tips[h][shake_end:]) for h in ("left", "right")])
    grip = np.stack([td.track[f"{h}_grip"][shake_end:] >= 0.5 for h in ("left", "right")]).astype(float)
    return HumanDemo(take, {k: m(p) for k, p in hum["lm_world"].items()}, dict(hum["visible"]),
                     pos, grip, sum(1 for a, _, _ in td.events if a >= shake_end))


# --- replay --------------------------------------------------------------------------

def waypoints(demo: HumanDemo, f: Transform) -> tuple[list[Waypoint], list[Waypoint]]:
    """Both hands' waypoint lists (equal length) for the TwoHandRunner."""
    p = np.stack([f(demo.pos[k]) for k in (0, 1)])
    p[..., 2] = np.maximum(p[..., 2], MIN_Z)
    g = demo.grip
    n = g.shape[1]
    change = np.flatnonzero((np.diff(g, axis=1) != 0).any(axis=0)) + 1
    frames = sorted(set(range(0, n, STRIDE)) | set(change) | {n - 1})
    hold = ("hold", 0.0)
    left, right = [], []

    def add(k: int, wp: Waypoint) -> None:
        (left if k == 0 else right).append(wp)
        (right if k == 0 else left).append(hold)

    prev = np.zeros(2)
    for i in frames:
        for k in (0, 1):
            if g[k, i] and not prev[k]:                    # grasp: down onto the cloth, then close
                add(k, (np.r_[p[k, i, :2], GRASP_Z].view(GraspPoint), 0.0))
                add(k, (None, 1.0))
            elif not g[k, i] and prev[k]:                  # release where the hand is
                add(k, (None, 0.0))
        left.append((p[0, i], float(g[0, i])))
        right.append((p[1, i], float(g[1, i])))
        prev = g[:, i]
    return left, right


def run_replay(env: TwoHandEnv, level: Level, seed: int, demo: HumanDemo,
               transform_from_obs: Callable[[Obs], Transform], snap_grasps: bool = False) -> tuple[Obs, int]:
    """Replay the demo on scene (level, seed). ``snap_grasps`` moves each grasp to the nearest seen
    cloth point; it is off by default because it did not make the fold outcome less sensitive to
    1-3 cm placement shifts (checked on black_2, L0/L1), and open-loop replay is closer to the paper."""
    obs = env.reset(PROCEDURE, level, seed)
    runner = TwoHandRunner()
    runner.load(*waypoints(demo, transform_from_obs(obs)))
    steps = 0
    for steps in range(1, MAX_STEPS + 1):
        if runner.queue:                                   # snap a grasp onto the cloth seen right now
            head = runner.queue[0]
            if any(isinstance(t, GraspPoint) for t, _ in head):
                runner.queue[0] = tuple(
                    ((snap(t, obs) if snap_grasps else np.asarray(t, float).copy()), g)
                    if isinstance(t, GraspPoint) else (t, g) for t, g in head)
        acts = runner.next_actions()
        if acts is None:
            break
        obs = env.step2(acts)
    return obs, steps


# --- placements ----------------------------------------------------------------------

def true_placement(ref_lm: dict[str, np.ndarray]) -> Callable[[Obs], Transform]:
    """Evaluator side: 2-D similarity (scale, yaw, shift) from the reference shirt to the
    scene's ground-truth landmarks at reset (Umeyama). Height is kept."""
    def build(obs: Obs) -> Transform:
        names = sorted(ref_lm)
        src = np.array([ref_lm[n][:2] for n in names])
        dst = np.array([obs.landmarks[n].xyz[:2] for n in names])
        ms, md = src.mean(0), dst.mean(0)
        a, b = src - ms, dst - md
        u, s, vt = np.linalg.svd(b.T @ a)
        d = np.sign(np.linalg.det(u @ vt)) or 1.0
        r = u @ np.diag([1.0, d]) @ vt
        scale = (s * [1.0, d]).sum() / (a ** 2).sum()

        def f(x: np.ndarray) -> np.ndarray:
            out = np.array(x, float)
            out[..., :2] = (out[..., :2] - ms) @ (scale * r).T + md
            return out
        return f
    return build


def ditto_placement(demo: HumanDemo, seed: int = 0) -> Callable[[Obs], Transform]:
    """DITTO's own estimate: RANSAC yaw + translation from the demo's visible landmarks to the
    landmarks the robot sees (same step as zupa.models.ditto.policy.DittoBaseline)."""
    def build(obs: Obs) -> Transform:
        common = [n for n, lm in obs.landmarks.items()
                  if lm.visible and demo.visible.get(n, False) and n in demo.landmarks]
        src = np.array([demo.landmarks[n] for n in common])
        dst = np.array([obs.landmarks[n].xyz for n in common], float)
        r, t, _ = ransac_rigid(src, dst, yaw_only=True, seed=seed)
        return lambda x: warp(x, r, t)
    return build


def no_placement(obs: Obs) -> Transform:
    return lambda x: np.array(x, float)


# --- trials --------------------------------------------------------------------------

def _yaw(f: Transform, at: np.ndarray) -> float:
    d = f(np.stack([at, at + [1.0, 0.0, 0.0]]))
    return float(np.arctan2(d[1, 1] - d[0, 1], d[1, 0] - d[0, 0]))


def path_error(demo: HumanDemo, f_est: Transform, f_true: Transform) -> dict:
    """Table-II-style error of the transferred trajectory: rotation (rad) and translation (m)
    between DITTO's placement and the true one, over the demo's fingertip paths."""
    pts = demo.pos.reshape(-1, 3)
    onset = np.concatenate([demo.pos[k][np.flatnonzero(np.diff(demo.grip[k], prepend=0) > 0)] for k in (0, 1)])
    c = pts.mean(axis=0)
    rot = abs((_yaw(f_est, c) - _yaw(f_true, c) + np.pi) % (2 * np.pi) - np.pi)
    d = np.linalg.norm((f_est(pts) - f_true(pts))[:, :2], axis=1)
    dg = np.linalg.norm((f_est(onset) - f_true(onset))[:, :2], axis=1)
    return {"rot_err_rad": round(rot, 4), "trans_err_m": round(float(d.mean()), 4),
            "grasp_err_m": round(float(dg.mean()), 4)}


def score(final: Obs, target: Obs) -> dict:
    tpl = FoldTemplate(procedure_id=PROCEDURE, mask=target.garment_mask.copy(),
                       landmarks={n: lm.xyz.copy() for n, lm in target.landmarks.items()})
    return {"success": bool(success(final, tpl)), "iou": round(mask_iou(final.garment_mask, tpl.mask), 4),
            "lm_err_m": round(max_landmark_error(final, tpl), 4)}


def run(takes: list[str], levels: list[str], seeds: list[int], log=print) -> list[dict]:
    env = TwoHandEnv()
    _, ref_lm = sim_scene(env, *REF_SCENE)
    offsets = tracker_offsets()
    rows = []
    for take in takes:
        demo = human_demo(take, ref_lm, offsets)
        for level in levels:
            for seed in seeds:
                t0 = time.perf_counter()
                obs0 = env.reset(PROCEDURE, level, seed)
                f_true = true_placement(ref_lm)(obs0)
                target, n_target = run_replay(env, level, seed, demo, true_placement(ref_lm))
                for name, build in (("ditto", ditto_placement(demo)), ("none", no_placement)):
                    final, n = run_replay(env, level, seed, demo, build)
                    rows.append({"take": take.replace("z2_daily_sstshirt_", ""), "grasps": demo.n_grasps,
                                 "level": level, "seed": seed, "method": name,
                                 **path_error(demo, build(obs0), f_true), **score(final, target),
                                 "actions": n, "target_actions": n_target})
                r = rows[-2]
                log(f"{rows[-1]['take']:9s} {level} seed {seed}: ditto path {r['trans_err_m'] * 100:.1f} cm "
                    f"{r['rot_err_rad']:.3f} rad, fold {'ok ' if r['success'] else 'fail'} iou {r['iou']:.2f} | "
                    f"none path {rows[-1]['trans_err_m'] * 100:.1f} cm, iou {rows[-1]['iou']:.2f} "
                    f"({time.perf_counter() - t0:.0f}s)")
    env.close()
    return rows


def write(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "replay_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def rate(sel):
        return f"{sum(r['success'] for r in sel) / len(sel):.0%} ({sum(r['success'] for r in sel)}/{len(sel)})"

    def mean(sel, k):
        return np.mean([r[k] for r in sel])

    levels = sorted({r["level"] for r in rows})
    takes = sorted({r["take"] for r in rows})
    lines = ["# Two-hand DITTO on Flat'n'Fold human demos (grid simulator, two grippers)", "",
             ("Own experiment, not comparable with the one-gripper five-way comparison. "
              "Target = the human's moves replayed with the true shirt placement; DITTO = the same moves "
              "with its own RANSAC yaw + translation estimate from landmarks; none = no alignment."), "",
             "## Path error (Table-II style: transferred trajectory vs the true placement)", "",
             "| Method | Level | rot mean (rad) | rot median | trans mean (m) | trans median | at grasps mean (m) |",
             "|---|---|---|---|---|---|---|"]
    for m in ("ditto", "none"):
        for lv in [*levels, "All"]:
            sel = [r for r in rows if r["method"] == m and (lv == "All" or r["level"] == lv)]
            rot, tr = [r["rot_err_rad"] for r in sel], [r["trans_err_m"] for r in sel]
            lines.append(f"| {m} | {lv} | {np.mean(rot):.4f} | {np.median(rot):.4f} | {np.mean(tr):.4f} | "
                         f"{np.median(tr):.4f} | {mean(sel, 'grasp_err_m'):.4f} |")
    lines += ["", "## Fold success in the simulator (secondary)", "",
              ("Read with care: replaying the TRUE placement shifted by only 1-3 cm already fails "
               "(black_2, L0/L1: IoU 0.09-0.92, not monotonic in the shift), because the folded stack is "
               "small and 4-8 open-loop moves compound. The path error above is the stable number."), "",
              "| Method | " + " | ".join(levels) + " | All |", "|---|" + "---|" * (len(levels) + 1)]
    for m in ("ditto", "none"):
        sel = [r for r in rows if r["method"] == m]
        lines.append(f"| {m} | " + " | ".join(rate([r for r in sel if r["level"] == lv]) for lv in levels)
                     + f" | {rate(sel)} |")
    lines += ["", "## DITTO by take", "", "| Take | human grasps | success | mean IoU | mean landmark err (cm) |",
              "|---|---|---|---|---|"]
    for t in takes:
        sel = [r for r in rows if r["method"] == "ditto" and r["take"] == t]
        lines.append(f"| {t} | {sel[0]['grasps']} | {rate(sel)} | {mean(sel, 'iou'):.2f} | "
                     f"{mean(sel, 'lm_err_m') * 100:.1f} |")
    (out / "replay_summary.md").write_text("\n".join(lines) + "\n")
    (out / "replay_summary.json").write_text(json.dumps({
        m: {"success": sum(r["success"] for r in rows if r["method"] == m) / sum(r["method"] == m for r in rows),
            "by_level": {lv: sum(r["success"] for r in rows if r["method"] == m and r["level"] == lv)
                         / sum(r["method"] == m and r["level"] == lv for r in rows) for lv in levels}}
        for m in ("ditto", "none")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="one take, L0 and L1, seed 0")
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/flatnfold"))
    args = ap.parse_args()
    takes = [t for t in sorted(p.name for p in (RAW / "human_sstshirt").iterdir() if p.is_dir())
             if take_landmarks(t)["usable"]]
    if args.quick:
        rows = run(takes[:1], ["L0", "L1"], [0])
    else:
        rows = run(takes, ["L0", "L1", "L2", "L3"], [0, 1, 2])
    write(rows, args.out / ("quick" if args.quick else ""))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
