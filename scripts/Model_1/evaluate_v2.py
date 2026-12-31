"""Matched evaluation of Model 1 v2 on the shared grid harness, with demo ablations.

Same scenes, demos, targets, scoring and perturbations as ``evaluate_matched.py``
(scene seed s, demo seed s + DEMO_SEED_OFFSET, target = expert result on seed s),
because every trial goes through ``eval.harness.run_trial``. Variants:

  correct   the harness's demo
  wrong     a demo of a different procedure on the same garment, same level and
            demo seed (towel half <-> quarters, T-shirt basic <-> sleeves-in);
            procedures with no same-garment sibling are skipped
  none      demo features zeroed
  noplan    v7 only: demo frames kept, the aligned demo path withheld (what the path adds)
  nofollow  v8 only: the aligned path kept as input, the replay switch held off (what the switch adds)

If the policy ignores the demonstration, ``wrong`` and ``none`` score like
``correct``. Writes ``<out>/<variant>.csv`` (harness CSV fields) and summary.md.
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WRONG = {"fold_towel_half": "fold_towel_quarters", "fold_towel_quarters": "fold_towel_half",
         "fold_tshirt_basic": "fold_tshirt_sleeves_in", "fold_tshirt_sleeves_in": "fold_tshirt_basic"}


def _run(job: dict) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    from envs import make_env
    from envs.scripted import record_demo, template_from_demo
    from eval.gate1 import DEMO_SEED_OFFSET, PERTURB_AT_STEP, load_experiment, row
    from eval.harness import run_trial
    from interfaces.schema import Perturbation

    from Model_1.act_v2 import load_v2

    cfg = load_experiment()
    env, rows = make_env("grid"), []
    pid = job["procedure"]
    for variant in job["variants"]:
        if variant == "wrong" and pid not in WRONG:
            continue
        if job["ckpt"] == "ditto":                         # reference row on the same scenes
            from ditto_baseline.policy import make_policy
            policy = make_policy()
        else:
            policy = load_v2(job["ckpt"], device="cpu", demo_mode=variant if variant in ("none", "noplan", "nofollow") else "correct",
                             **({"execute": job["execute"]} if job["execute"] else {}),
                             **({"ensemble": job["ensemble"]} if job["ensemble"] else {}),
                             **({"snap": job["snap"]} if job.get("snap") else {}),
                             **({"done_threshold": job["done_threshold"]} if job.get("done_threshold") else {}),
                             **({"gate": job["gate"]} if job.get("gate") else {}))
            policy.name = f"m1_v2_{variant}"
        for level in job["levels"]:
            for seed in job["seeds"] or cfg["seeds"]:
                target = template_from_demo(record_demo(env, pid, level, seed))
                demo_pid = WRONG[pid] if variant == "wrong" else pid
                demo = record_demo(env, demo_pid, level, seed + DEMO_SEED_OFFSET)
                kinds = ["none", *(cfg["perturbations"] if job["perturb"] else [])]
                for kind in kinds:
                    pert = None if kind == "none" else Perturbation(kind=kind, at_step=PERTURB_AT_STEP)
                    rec = run_trial(policy, env, demo, pid, level, seed, target,
                                    perturbation=pert, max_steps=cfg["max_steps"])
                    r = row(rec)
                    r["variant"] = variant
                    rows.append(r)
                    print(f"{variant:7s} {pid:24s} {level} s{seed} {kind:22s} "
                          f"{'OK ' if r['success'] else 'no '} iou={r['final_iou']} n={r['actions']}", flush=True)
    env.close()
    return rows


def summarize(rows: list[dict]) -> str:
    def rate(rs):
        s = sum(str(r["success"]) == "True" for r in rs)
        return f"{100 * s / len(rs):.0f}% ({s}/{len(rs)})" if rs else "-"
    out = ["# Model 1 v2: matched grid evaluation", ""]
    variants = sorted({r["variant"] for r in rows}, key=["correct", "wrong", "none", "noplan", "nofollow"].index)
    levels = sorted({r["level"] for r in rows})
    out += ["| Variant | " + " | ".join(levels) + " | All unperturbed | Perturbed |",
            "|---" * (len(levels) + 3) + "|"]
    for v in variants:
        rs = [r for r in rows if r["variant"] == v]
        un = [r for r in rs if r["perturbation"] == "none"]
        out.append(f"| {v} | " + " | ".join(rate([r for r in un if r["level"] == lv]) for lv in levels)
                   + f" | {rate(un)} | {rate([r for r in rs if r['perturbation'] != 'none'])} |")
    out += ["", "## Unperturbed, per procedure (correct demo)", "", "| Procedure | Success | Mean IoU | Mean actions |",
            "|---|---|---|---|"]
    corr = [r for r in rows if r["variant"] == "correct" and r["perturbation"] == "none"]
    for pid in sorted({r["procedure"] for r in corr}):
        rs = [r for r in corr if r["procedure"] == pid]
        out.append(f"| {pid} | {rate(rs)} | {sum(float(r['final_iou']) for r in rs) / len(rs):.3f} | "
                   f"{sum(int(r['actions']) for r in rs) / len(rs):.0f} |")
    pert = [r for r in rows if r["variant"] == "correct" and r["perturbation"] != "none"]
    if pert:
        out += ["", "## Per perturbation (correct demo)", "", "| Perturbation | Success |", "|---|---|"]
        for k in sorted({r["perturbation"] for r in pert}):
            out.append(f"| {k} | {rate([r for r in pert if r['perturbation'] == k])} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    from interfaces.loaders import dev_procedures
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="a v2 checkpoint, or 'ditto' for the DITTO baseline")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--procedures", nargs="+", default=None)
    p.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    p.add_argument("--variants", nargs="+", default=["correct"], choices=["correct", "wrong", "none", "noplan", "nofollow"])
    p.add_argument("--perturb", action="store_true", help="also run the five perturbations")
    p.add_argument("--execute", type=int, default=0, help="override actions per chunk (0 = checkpoint's)")
    p.add_argument("--ensemble", type=float, default=0.0,
                   help="ACT temporal ensembling weight decay (0 = off; ACT uses 0.01)")
    p.add_argument("--snap", type=float, default=0.0,
                   help="v7 decoding: target a plan point exactly when its pointer weight is at least this (0 = off)")
    p.add_argument("--done-threshold", type=float, default=0.0, help="override the stop threshold (0 = 0.5)")
    p.add_argument("--gate", default=None, choices=["once", "replan"],
                   help="v8: decide to replay the demo once, or re-check every chunk (default replan)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="scene seeds for model selection (default: the matched evaluation's 0-2); "
                        "tune on validation seeds, report on the defaults")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args(argv)
    procs = a.procedures or dev_procedures()
    if a.checkpoint == "ditto" and set(a.variants) != {"correct"}:
        raise ValueError("DITTO runs with the correct demo only")
    if not set(procs) <= set(dev_procedures()):
        raise ValueError("matched evaluation runs on development procedures only")
    jobs = [{"procedure": pid, "levels": [lv], "variants": a.variants, "ckpt": a.checkpoint,
             "perturb": a.perturb, "execute": a.execute, "seeds": a.seeds, "ensemble": a.ensemble,
             "snap": a.snap, "done_threshold": a.done_threshold, "gate": a.gate} for pid in procs for lv in a.levels]
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        rows = [r for rs in ex.map(_run, jobs) for r in rs]
    a.out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    for v in {r["variant"] for r in rows}:
        with open(a.out / f"{v}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if r["variant"] == v)
    text = summarize(rows)
    (a.out / "summary.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
