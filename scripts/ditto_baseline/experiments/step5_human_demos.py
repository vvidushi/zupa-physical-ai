"""Step 5: DITTO from real human demos (Flat'n'Fold, human-hands-v3), through the shared harness.

Until run_eval gets Shreya's demo-source option, this copies run_eval's loop exactly: the same
scenes (fold_tshirt_basic, L0-L3, seeds 0-2), the same success target
(template_from_demo(record_demo(env, pid, level, seed))), the same run_trial and 200-step limit.
Only the demo changes: each of the 7 clean human demos, loaded with load_demo(frame="sim").

Rows per scene:
  ditto        / ditto_scale  x 7 human demos   (the question)
  ditto_simdemo                                 (DITTO from the usual simulator demo, reference)
  scripted                                      (reference)
Logged for every DITTO trial (Shreya asked): points in the human track, points kept, thinning tolerance.

Run from scripts/:  PYTHONPATH=. python ditto_baseline/experiments/step5_human_demos.py
"""

import csv
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from envs import make_env
from envs.scripted import PickPlacePolicy, record_demo, template_from_demo
from eval.harness import run_trial
from interfaces.loaders import load_demo

from ditto_baseline.policy import make_policy, make_policy_scale

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "scripts" / "ditto_baseline" / "two_hand_results"

NAME = "step5_human_demos"
OUTS = [RESULTS / NAME]
DATA = REPO / "data"
PID, LEVELS, SEEDS, MAX_STEPS, DEMO_SEED_OFFSET = (
    "fold_tshirt_basic",
    ["L0", "L1", "L2", "L3"],
    [0, 1, 2],
    200,
    1000,
)
CLEAN = ["0033", "0041", "0046", "0047", "0062", "0146", "0147"]

human = {
    e: load_demo(
        PID,
        episode_id=f"ep_flatnfold_{e}",
        prod_dir=DATA / "warehouse/releases/prod-v1",
        annotations_dir=DATA / "warehouse-annotations-v3",
        frame="sim",
    )
    for e in CLEAN
}
env = make_env("grid")
rows = []
t0 = time.perf_counter()


def trial(model, policy, demo, demo_id, level, seed, target):
    rec = run_trial(policy, env, demo, PID, level, seed, target, max_steps=MAX_STEPS)
    rows.append(
        {
            "model": model,
            "demo": demo_id,
            "level": level,
            "seed": seed,
            "success": bool(rec.success),
            "final_iou": round(float(rec.final_iou), 4),
            "landmark_error_cm": round(float(rec.landmark_error) * 100, 2),
            "actions": rec.action_count,
            "points_skipped": getattr(policy, "points_skipped", ""),
            "points_total": getattr(policy, "points_total", ""),
            "points_kept": getattr(policy, "points_kept", ""),
            "thin_tol_m": getattr(policy, "thin_tol", ""),
            "planned_actions": getattr(policy, "planned_actions", ""),
            "inliers": getattr(policy, "inliers", ""),
            "size_factor": round(policy.size_factor, 3) if hasattr(policy, "size_factor") else "",
        }
    )
    return rec.success


for level in LEVELS:
    for seed in SEEDS:
        target = template_from_demo(record_demo(env, PID, level, seed))
        simdemo = record_demo(env, PID, level, seed + DEMO_SEED_OFFSET)
        trial("scripted", PickPlacePolicy(), simdemo, "sim", level, seed, target)
        trial("ditto_simdemo", make_policy(seed), simdemo, "sim", level, seed, target)
        ok = {}
        for e, demo in human.items():
            ok[e] = trial("ditto", make_policy(seed), demo, e, level, seed, target)
            trial("ditto_scale", make_policy_scale(seed), demo, e, level, seed, target)
        print(
            f"{level} seed {seed}: ditto(human) "
            + " ".join(f"{e}={'ok' if s else '-'}" for e, s in ok.items())
            + f"  | {time.perf_counter() - t0:.0f}s",
            flush=True,
        )
env.close()

# --- write ----------------------------------------------------------------------------------
out = OUTS[0]
out.mkdir(parents=True, exist_ok=True)
with open(out / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def rate(rs):
    return (
        f"{100 * np.mean([r['success'] for r in rs]):.0f}% ({sum(r['success'] for r in rs)}/{len(rs)})"
        if rs
        else "-"
    )


by = defaultdict(list)
for r in rows:
    by[(r["model"], r["level"])].append(r)
models = ["ditto", "ditto_scale", "ditto_simdemo", "scripted"]
lines = [
    "# Step 5: DITTO from human demos",
    "",
    (
        f"{len(rows)} trials, {PID}, L0-L3 x seeds 0-2, 7 clean human demos "
        f"({', '.join(CLEAN)}), load_demo(frame='sim'), human-hands-v3. "
        f"{(time.perf_counter() - t0) / 60:.0f} min."
    ),
    "",
    "## Success rate, unperturbed",
    "",
    "| Model | Demo | L0 | L1 | L2 | L3 | All | Mean IoU | Median landmark err (cm) |",
    "|---|---|---|---|---|---|---|---|---|",
]
for m in models:
    allr = [r for r in rows if r["model"] == m]
    lines.append(
        f"| {m} | {'human x7' if m.startswith('ditto') and m != 'ditto_simdemo' else 'simulator'} | "
        + " | ".join(rate(by[(m, lv)]) for lv in LEVELS)
        + f" | {rate(allr)} | "
        f"{np.mean([r['final_iou'] for r in allr]):.3f} | {np.median([r['landmark_error_cm'] for r in allr]):.1f} |"
    )
lines += [
    "",
    "## Official ditto, per human demo (12 scenes each)",
    "",
    "| Demo | Success | Mean IoU | Shake-out points skipped | Points left | Points kept | Thinning tol (cm) | Actions used |",
    "|---|---|---|---|---|---|---|---|",
]
for e in CLEAN:
    rs = [r for r in rows if r["model"] == "ditto" and r["demo"] == e]
    lines.append(
        f"| {e} | {rate(rs)} | {np.mean([r['final_iou'] for r in rs]):.3f} | {rs[0]['points_skipped']} | {rs[0]['points_total']} | "
        f"{int(np.median([r['points_kept'] for r in rs]))} | {100 * np.median([r['thin_tol_m'] for r in rs]):.1f} | "
        f"{int(np.median([r['actions'] for r in rs]))} |"
    )
(out / "summary.md").write_text("\n".join(lines) + "\n")
(out / "summary.json").write_text(json.dumps({"trials": len(rows), "demos": CLEAN}, indent=2))
for o in OUTS[1:]:
    shutil.copytree(out, o, dirs_exist_ok=True)
print("\n".join(lines))
