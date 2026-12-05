"""Step 5c: why DITTO scores 0% with human demos. Evidence tables for the report.

Part 1, what each human folded: every grasp after the shake-out, labelled in the demo shirt's own body
frame (a: left -> right, b: hem -> collar, body spans about -0.5..0.5), with the rules of
flatnfold/segments.py plus 'half_down' (collar onto hem, what the simulator script does) next to
'half_up' (hem onto collar). The simulator demo is labelled the same way.

Part 2, where each trial goes wrong (fold_tshirt_basic, L0 seeds 0-2, same loop as eval.harness.run_trial):
landmark-fit residual, grasps that caught cloth, final IoU, final garment area, and where the garment ends
up along the shirt's length (0 = collar end, 1 = hem end of the flat shirt), against the target and
against doing nothing. ditto (rigid, the paper) and ditto_affine (extra) for the 7 clean human demos;
scripted and ditto with the simulator demo as references.

Run from scripts/:  PYTHONPATH=. python ditto_baseline/experiments/step5c_diagnosis.py
"""

import csv
import shutil
from pathlib import Path

import numpy as np
from envs import make_env
from envs.cloth_env import hands
from envs.scripted import PickPlacePolicy, record_demo, template_from_demo
from eval.harness import govern_bimanual_action
from eval.metrics import mask_iou, max_landmark_error, success
from interfaces.loaders import load_demo

from ditto_baseline.geometry import warp
from ditto_baseline.policy import _after_shake_out, make_policy, make_policy_affine

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step5c_diagnosis"
OUTS = [RESULTS / NAME]
DATA = REPO / "data"
PID, CLEAN, SEEDS = (
    "fold_tshirt_basic",
    ["0033", "0041", "0046", "0047", "0062", "0146", "0147"],
    [0, 1, 2],
)
KW = {
    "prod_dir": DATA / "warehouse/releases/prod-v1",
    "annotations_dir": DATA / "warehouse-annotations-v3",
    "frame": "sim",
}
TINY_M, OFF_A, OFF_B, SIDE_START, INWARD, TRAVEL = 0.04, 1.3, 0.9, 0.25, 0.15, 0.3  # segments.py
out_lines: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    out_lines.append(s)


# --- part 1: what was folded ------------------------------------------------------------------


def body_frame(lm: dict) -> tuple:
    p = {k: np.asarray(v, float)[:2] for k, v in lm.items()}
    u = (p["hem_R"] - p["hem_L"]) + (p["shoulder_R"] - p["shoulder_L"])
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    mirrored = (p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v < 0
    origin = (p["hem_L"] + p["hem_R"] + p["shoulder_L"] + p["shoulder_R"]) / 4
    width = float((p["hem_R"] - p["hem_L"]) @ u)
    height = float((p["collar"] - (p["hem_L"] + p["hem_R"]) / 2) @ v)
    return lambda xy: np.array(
        [(xy[:2] - origin) @ u / width, (xy[:2] - origin) @ v / height]
    ), mirrored


def label(n_hands: int, ab0: list, ab1: list, moved: float) -> str:
    if moved < TINY_M:
        return "tiny"
    if any(abs(a) > OFF_A or abs(b) > OFF_B for a, b in (*ab0, *ab1)):
        return "off_shirt"
    if n_hands == 1:
        (a0, _), (a1, _) = ab0[0], ab1[0]
        if abs(a0) > SIDE_START and abs(a1) < abs(a0) - INWARD:
            return "side_in_L" if a0 < 0 else "side_in_R"
        return "other"
    s, e = np.mean(ab0, axis=0), np.mean(ab1, axis=0)
    if s[1] < -0.2 and e[1] - s[1] > TRAVEL:
        return "half_up"
    if s[1] > 0.2 and s[1] - e[1] > TRAVEL:
        return "half_down"
    if abs(e[0] - s[0]) > TRAVEL and np.sign(s[0]) != np.sign(e[0]):
        return "sideways"
    return "other"


def grasps(demo) -> list[str]:
    pos = np.stack([demo.hands[h].pos for h in ("left", "right")], axis=1).astype(float)
    grip = np.stack([demo.hands[h].gripper for h in ("left", "right")], axis=1).astype(float)
    start = _after_shake_out(pos, grip)
    pos, closed = pos[start:], grip[start:] >= 0.5
    to_ab, mirrored = body_frame({k: lm.xyz for k, lm in demo.frames[0].landmarks.items()})
    edges = np.flatnonzero(np.diff(np.r_[0, closed.any(axis=1).astype(int), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        hs = [h for h in (0, 1) if closed[a:b, h].any()]
        ab0, ab1, moved = [], [], 0.0
        for h in hs:
            on = a + np.flatnonzero(closed[a:b, h])
            p0, p1 = pos[on[0], h], pos[on[-1], h]
            ab0.append(to_ab(p0))
            ab1.append(to_ab(p1))
            moved = max(moved, float(np.linalg.norm(p1[:2] - p0[:2])))
        out.append(label(len(hs), ab0, ab1, moved) + ("(L+R)" if len(hs) == 2 else ""))
    return out + (["MIRRORED"] if mirrored else [])


human = {e: load_demo(PID, episode_id=f"ep_flatnfold_{e}", **KW) for e in CLEAN}
env = make_env("grid")
say("## Part 1: what each demo folds (grasps after the shake-out, in its own shirt's body frame)")
say()
say("| Demo | Grasps, in order | Body fold |")
say("|---|---|---|")
seq_sim = grasps(record_demo(env, PID, "L0", 1000))
for name, seq in [
    ("simulator demo (the target's fold)", seq_sim),
    *((e, grasps(d)) for e, d in human.items()),
]:
    body = ", ".join(s for s in seq if s.startswith(("half", "sideways"))) or "none"
    say(f"| {name} | {', '.join(seq)} | {body} |")

# --- part 2: where each trial goes wrong ------------------------------------------------------


def along(mask: np.ndarray, c_uv: np.ndarray, h_uv: np.ndarray) -> float:
    """Mean position of the garment's pixels along the flat shirt: 0 = collar end, 1 = hem end."""
    rows, cols = np.nonzero(mask)
    d = h_uv - c_uv
    return float(np.mean(((np.c_[cols, rows] - c_uv) @ d) / (d @ d)))


def replay(policy, demo, seed, target):
    """eval.harness.run_trial without perturbations, plus how many grasps caught cloth."""
    obs = env.reset(procedure_id=PID, level="L0", seed=seed)
    policy.reset(demo)
    prev, hit, miss, resid = np.zeros(2, dtype=bool), 0, 0, []
    for i in range(200):
        a = policy.act(obs)
        if a is None:
            break
        if i == 0 and hasattr(policy, "alignment") and demo.source == "flatnfold":
            r, t = policy.alignment
            lm = {k: v.xyz for k, v in demo.frames[0].landmarks.items() if v.visible}
            resid = [
                100 * np.linalg.norm(warp(lm[k], r, t)[:2] - obs.landmarks[k].xyz[:2])
                for k in lm
                if k in obs.landmarks and obs.landmarks[k].visible
            ]
        obs = env.step(govern_bimanual_action(a))
        now = hands(a)[2] >= 0.5
        for h in np.flatnonzero(now & ~prev):
            caught = len(env.sim.held(h)) > 0
            hit, miss = hit + caught, miss + (not caught)
        prev = now
    return obs, hit, miss, resid


rows = []
for seed in SEEDS:
    target = template_from_demo(record_demo(env, PID, "L0", seed))
    simdemo = record_demo(env, PID, "L0", seed + 1000)
    obs0 = env.reset(procedure_id=PID, level="L0", seed=seed)
    c_uv = obs0.landmarks["collar"].uv.astype(float)
    h_uv = (obs0.landmarks["hem_L"].uv + obs0.landmarks["hem_R"].uv).astype(float) / 2
    flat_area = int(obs0.garment_mask.sum())
    base = {
        "seed": seed,
        "target_along": round(along(target.mask, c_uv, h_uv), 2),
        "target_area": round(target.mask.sum() / flat_area, 2),
    }
    rows.append(
        {
            **base,
            "model": "do nothing",
            "demo": "-",
            "iou": round(mask_iou(obs0.garment_mask, target.mask), 3),
            "lm_err_cm": round(100 * max_landmark_error(obs0, target), 1),
            "success": False,
            "area": 1.0,
            "along": round(along(obs0.garment_mask, c_uv, h_uv), 2),
            "grasps_caught": "",
            "fit_median_cm": "",
            "fit_max_cm": "",
        }
    )
    runs = [
        ("scripted", "sim", PickPlacePolicy(), simdemo),
        ("ditto", "sim", make_policy(seed), simdemo),
    ]
    runs += [
        (m, e, f(seed), human[e])
        for e in CLEAN
        for m, f in (("ditto", make_policy), ("ditto_affine", make_policy_affine))
    ]
    for model, demo_id, pol, demo in runs:
        obs, hit, miss, resid = replay(pol, demo, seed, target)
        rows.append(
            {
                **base,
                "model": model,
                "demo": demo_id,
                "iou": round(mask_iou(obs.garment_mask, target.mask), 3),
                "lm_err_cm": round(100 * max_landmark_error(obs, target), 1),
                "success": bool(success(obs, target)),
                "area": round(obs.garment_mask.sum() / flat_area, 2),
                "along": round(along(obs.garment_mask, c_uv, h_uv), 2),
                "grasps_caught": f"{hit}/{hit + miss}",
                "fit_median_cm": round(float(np.median(resid)), 1) if resid else "",
                "fit_max_cm": round(float(np.max(resid)), 1) if resid else "",
            }
        )
    print(f"seed {seed} done", flush=True)
env.close()

say()
say(
    "## Part 2: where each trial ends up (fold_tshirt_basic, L0, seeds 0-2; values are the mean over the 3 seeds)"
)
say()
t_along = np.mean([r["target_along"] for r in rows])
t_area = np.mean([r["target_area"] for r in rows])
say(
    f"Target (the simulator script's fold): garment area {t_area:.2f} of the flat shirt, centred at {t_along:.2f} "
    "along the shirt (0 = collar end, 1 = hem end). Success needs IoU >= 0.75 and every landmark within 3 cm."
)
say()
say(
    "| Model | Demo | Success | IoU | Max landmark err (cm) | Garment area (flat = 1) | Centre along shirt | Grasps that caught cloth | Fit error median / max (cm) |"
)
say("|---|---|---|---|---|---|---|---|---|")
keys = [
    ("do nothing", "-"),
    ("scripted", "sim"),
    ("ditto", "sim"),
    *((m, e) for e in CLEAN for m in ("ditto", "ditto_affine")),
]
for m, e in keys:
    rs = [r for r in rows if r["model"] == m and r["demo"] == e]
    hits = [tuple(map(int, r["grasps_caught"].split("/"))) for r in rs if r["grasps_caught"]]
    caught = f"{sum(h for h, _ in hits)}/{sum(n for _, n in hits)}" if hits else "-"
    fit = (
        f"{np.mean([r['fit_median_cm'] for r in rs]):.1f} / {np.mean([r['fit_max_cm'] for r in rs]):.1f}"
        if rs[0]["fit_median_cm"] != ""
        else "-"
    )
    say(
        f"| {m} | {e} | {sum(r['success'] for r in rs)}/{len(rs)} | {np.mean([r['iou'] for r in rs]):.2f} | "
        f"{np.mean([r['lm_err_cm'] for r in rs]):.0f} | {np.mean([r['area'] for r in rs]):.2f} | "
        f"{np.mean([r['along'] for r in rs]):.2f} | {caught} | {fit} |"
    )

out = OUTS[0]
out.mkdir(parents=True, exist_ok=True)
with open(out / "trials.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / "summary.md").write_text(
    "# Step 5c: why DITTO scores 0% with human demos\n\n" + "\n".join(out_lines) + "\n"
)
for o in OUTS[1:]:
    shutil.copytree(out, o, dirs_exist_ok=True)
