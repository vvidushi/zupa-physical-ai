"""298-81: run the DITTO baseline through the shared evaluation harness.

Same matched keys as Gate 1 -- (procedure, level, seed) on the dev split, plus one run
per perturbation -- and the same demo/target construction: the target is the scripted
fold on the scene itself, the demo is the scripted fold on another scene of the same
procedure (seed + DEMO_SEED_OFFSET). So DITTO never sees its own test scene.

    python ditto_baseline/run_ditto_harness.py [--backend grid] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from zupa.envs import make_env
from zupa.envs.scripted import record_demo, template_from_demo
from zupa.eval.gate1 import (
    CSV_FIELDS,
    DEMO_SEED_OFFSET,
    PERTURB_AT_STEP,
    _check_record,
    load_experiment,
    row,
)
from zupa.eval.harness import run_trial
from zupa.interfaces.loaders import HeldOutLeakError, dev_procedures, heldout_procedures
from zupa.interfaces.schema import Perturbation
from zupa.models.ditto.policy import DittoBaseline


def run(backend: str, log=print) -> tuple[list[dict], list[str]]:
    cfg = load_experiment()
    procedures = dev_procedures()
    leaked = sorted(set(procedures) & set(heldout_procedures()))
    if leaked:
        raise HeldOutLeakError(f"refused held-out procedures {leaked}")

    env = make_env(backend)
    rows, problems = [], []
    for pid in procedures:
        for level in cfg["levels"]:
            for seed in cfg["seeds"]:
                target = template_from_demo(record_demo(env, pid, level, seed))
                demo = record_demo(env, pid, level, seed + DEMO_SEED_OFFSET)
                for kind in ["none", *cfg["perturbations"]]:
                    pert = None if kind == "none" else Perturbation(kind=kind, at_step=PERTURB_AT_STEP)
                    rec = run_trial(DittoBaseline(), env, demo, pid, level, seed, target,
                                    perturbation=pert, max_steps=cfg["max_steps"])
                    problems += _check_record(rec)
                    rows.append(row(rec))
            hits = [r["success"] for r in rows if r["procedure"] == pid and r["level"] == level
                    and r["perturbation"] == "none"]
            log(f"{pid:24s} {level}: {sum(hits)}/{len(hits)} unperturbed")
    env.close()
    return rows, problems


def pct(xs: list[bool]) -> str:
    return f"{sum(xs) / len(xs):.0%} ({sum(xs)}/{len(xs)})" if xs else "-"


def write_report(rows: list[dict], problems: list[str], out: Path, backend: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    base = [r for r in rows if r["perturbation"] == "none"]
    levels = sorted({r["level"] for r in rows})
    procs = sorted({r["procedure"] for r in rows})
    kinds = sorted({r["perturbation"] for r in rows} - {"none"})

    def cell(sel):
        return pct([r["success"] for r in sel])

    lines = [
        f"# DITTO baseline through the shared harness ({backend} backend)", "",
        (f"{len(rows)} trials, {len({(r['procedure'], r['level'], r['seed']) for r in rows})} "
         f"matched scenes. Record problems: {len(problems)}."), "",
        ("DITTO here aligns the demo scene to the live scene from garment landmarks and replays the "
         "demonstrator's hand track. It is not the paper's LoFTR/RAFT pipeline."), "",
        "## Success rate, unperturbed", "",
        "| Procedure | " + " | ".join(levels) + " | All |", "|---|" + "---|" * (len(levels) + 1),
    ]
    for p in procs:
        lines.append(f"| {p} | " + " | ".join(cell([r for r in base if r['procedure'] == p and r['level'] == lv])
                                               for lv in levels) + f" | {cell([r for r in base if r['procedure'] == p])} |")
    lines.append("| **All** | " + " | ".join(cell([r for r in base if r['level'] == lv]) for lv in levels)
                 + f" | {cell(base)} |")
    mean = defaultdict(list)
    for r in base:
        mean[r["procedure"]].append((r["final_iou"], r["landmark_err_m"]))
    lines += ["", "## Mean final IoU and landmark error (unperturbed)", "", "| Procedure | IoU | max landmark error (m) |",
              "|---|---|---|"]
    for p in procs:
        ious, errs = zip(*mean[p])
        finite = [e for e in errs if e != float("inf")]
        lines.append(f"| {p} | {sum(ious) / len(ious):.2f} | {sum(finite) / len(finite):.3f} |" if finite
                     else f"| {p} | {sum(ious) / len(ious):.2f} | inf |")
    lines += ["", "## Success rate under perturbation", "", "| Perturbation | Success |", "|---|---|"]
    lines += [f"| {k} | {cell([r for r in rows if r['perturbation'] == k])} |" for k in kinds]
    if problems:
        lines += ["", "## Record problems", "", *[f"- {x}" for x in problems]]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({
        "backend": backend, "trials": len(rows), "problems": problems,
        "success_unperturbed": sum(r["success"] for r in base) / len(base),
        "success_by_level": {lv: sum(r["success"] for r in base if r["level"] == lv)
                             / sum(1 for r in base if r["level"] == lv) for lv in levels},
    }, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=("grid", "softgym"), default="grid")
    ap.add_argument("--out", type=Path, default=Path("ditto_baseline/results/harness_grid"))
    args = ap.parse_args(argv)
    rows, problems = run(args.backend)
    write_report(rows, problems, args.out, args.backend)
    print(f"wrote {args.out}/ ({len(rows)} trials, {len(problems)} record problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
