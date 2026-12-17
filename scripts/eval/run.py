"""Evaluation runner (298-79): any model through the same matched trials as Gate 1.

    python -m eval.run --policy scripted --policy random --quick
    python -m eval.run --policy zupa.models.m4_wm.policy:make_policy
    python -m eval.run --combine

``--policy`` is a built-in name (scripted, random) or ``module:factory``, where
``factory(seed)`` returns a policy with ``name``, ``reset(demo)`` and ``act(obs)``.
Each model owner writes one such factory (load the checkpoint, return the policy)
and runs it here, so every model faces the identical scenes, demos and targets.

Each model's trials go to results/eval/<model>/results.csv. ``--combine`` reads
every model's file and writes results/eval/summary.md and summary.json: the
side-by-side table for report section 4.4 and the model demo.

298A scope: dev procedures, with the levels, seeds and perturbations in
configs/experiment.yaml. The held-out protocol, repeated trials and bootstrap
statistics come in 298B.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

from envs import make_env
from envs.scripted import (
    PickPlacePolicy,
    RandomPolicy,
    record_demo,
    script_from_labels,
    template_from_demo,
)
from interfaces.loaders import REPO_ROOT, HeldOutLeakError, dev_procedures, heldout_procedures
from interfaces.schema import Demo, Perturbation

from eval.fold_labels import fold_labels
from eval.gate1 import (
    CSV_FIELDS,
    DEMO_SEED_OFFSET,
    PERTURB_AT_STEP,
    GateResult,
    _check_record,
    load_experiment,
    row,
)
from eval.harness import Policy, run_trial
from eval.metrics import FoldTemplate

RESULTS_DIR = REPO_ROOT / "results" / "eval"
HUMAN_KEY_MAX_STEPS = 400   # a human demo's folds can take more scripted steps than the procedure's
Factory = Callable[[int], Policy]

BUILTIN: dict[str, Factory] = {
    "scripted": lambda seed: PickPlacePolicy(),
    "random": lambda seed: RandomPolicy(seed=seed),
}


def resolve(spec: str) -> Factory:
    """A built-in name, or ``module:factory`` with ``factory(seed) -> policy``."""
    if spec in BUILTIN:
        return BUILTIN[spec]
    module, sep, attr = spec.partition(":")
    if not sep or not module or not attr:
        raise ValueError(f"--policy {spec!r}: use one of {sorted(BUILTIN)} or 'module:factory'")
    factory = getattr(importlib.import_module(module), attr)
    if not callable(factory):
        raise TypeError(f"--policy {spec!r}: {attr} is not callable")
    return factory


def target_for_demo(env, demo: Demo, procedure_id: str, level: str, seed: int) -> FoldTemplate:
    """The answer key for one scene: the scripted robot's fold of the test garment.

    A simulator demo is the procedure's own scripted fold, so the key is that script, as before.
    A human (Flat'n'Fold) demo folds its own way (all 7 clean T-shirt takes fold hem-up, DITTO
    report 7.4), so the robot performs the demo's folds instead (``eval.fold_labels``). The key
    stays a simulator result, in the simulator's frame and at its garment size.
    """
    if demo.source != "flatnfold":
        return template_from_demo(record_demo(env, procedure_id, level, seed))
    script = script_from_labels(fold_labels(demo))
    return template_from_demo(record_demo(env, procedure_id, level, seed,
                                          max_steps=HUMAN_KEY_MAX_STEPS, script=script))


def run_eval(factories: list[Factory], procedures: list[str] | None = None,
             levels: list[str] | None = None, seeds: list[int] | None = None,
             perturbations: list[str] | None = None, max_steps: int | None = None,
             backend: str = "grid", log=print) -> GateResult:
    """Every factory's policy on every (procedure, level, seed) key, unperturbed and per perturbation.

    Scene, demo and target are built once per key and shared by every policy, as in Gate 1.
    """
    cfg = load_experiment()
    procedures = procedures or dev_procedures()
    levels = levels or cfg["levels"]
    seeds = cfg["seeds"] if seeds is None else seeds
    perturbations = cfg["perturbations"] if perturbations is None else perturbations
    max_steps = max_steps or cfg["max_steps"]

    leaked = sorted(set(procedures) & set(heldout_procedures()))
    if leaked:
        raise HeldOutLeakError(f"298A evaluation runs on dev procedures only; refused {leaked}.")

    env = make_env(backend)
    out = GateResult()
    for pid in procedures:
        for level in levels:
            for seed in seeds:
                target = template_from_demo(record_demo(env, pid, level, seed))
                demo = record_demo(env, pid, level, seed + DEMO_SEED_OFFSET)
                keyed = []
                for kind in ["none", *perturbations]:
                    pert = None if kind == "none" else Perturbation(kind=kind, at_step=PERTURB_AT_STEP)
                    for factory in factories:
                        rec = run_trial(factory(seed), env, demo, pid, level, seed, target,
                                        perturbation=pert, max_steps=max_steps)
                        out.failures += _check_record(rec)
                        keyed.append(row(rec))
                scenes = {r["scene"] for r in keyed if r["scene"]}
                if len(scenes) > 1:
                    out.failures.append(f"{pid}/{level}/{seed}: policies started from "
                                        f"{len(scenes)} different scenes")
                out.rows += keyed
                done = {r["model"]: r["success"] for r in keyed if r["perturbation"] == "none"}
                log(f"{pid:24s} {level} seed {seed}: " + "  ".join(
                    f"{m}={'ok' if s else 'fail'}" for m, s in done.items()))
    env.close()
    return out


def write_results(res: GateResult, root: Path = RESULTS_DIR) -> list[Path]:
    """One results.csv per model, so each owner can re-run their model alone."""
    paths = []
    for model in sorted({r["model"] for r in res.rows}):
        path = root / model / "results.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(r for r in res.rows if r["model"] == model)
        paths.append(path)
    return paths


def _load_rows(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/results.csv")):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r["success"] = r["success"] == "True"
                r["final_iou"] = float(r["final_iou"])
                r["landmark_err_m"] = float(r["landmark_err_m"])
                r["actions"] = int(r["actions"])
                rows.append(r)
    return rows


def combine(root: Path = RESULTS_DIR) -> dict:
    """The side-by-side table over every model that has a results.csv under ``root``."""
    rows = _load_rows(root)
    models = sorted({r["model"] for r in rows})
    levels = sorted({r["level"] for r in rows})

    def pick(model: str, perturbed: bool, level: str | None = None) -> list[dict]:
        return [r for r in rows if r["model"] == model and (r["perturbation"] != "none") == perturbed
                and (level is None or r["level"] == level)]

    def rate(xs: list[dict]) -> float:
        return sum(r["success"] for r in xs) / len(xs) if xs else math.nan

    def pct(xs: list[dict]) -> str:
        return f"{rate(xs):.0%} ({sum(r['success'] for r in xs)}/{len(xs)})" if xs else "-"

    summary = {}
    for m in models:
        clean = pick(m, perturbed=False)
        finite = [r["landmark_err_m"] for r in clean if math.isfinite(r["landmark_err_m"])]
        summary[m] = {
            "trials": len([r for r in rows if r["model"] == m]),
            "success": rate(clean),
            "success_by_level": {lv: rate(pick(m, False, lv)) for lv in levels},
            "success_perturbed": rate(pick(m, perturbed=True)),
            "success_by_perturbation": {
                k: rate([r for r in pick(m, True) if r["perturbation"] == k])
                for k in sorted({r["perturbation"] for r in rows} - {"none"})},
            "mean_iou": statistics.fmean(r["final_iou"] for r in clean) if clean else math.nan,
            "median_landmark_err_m": statistics.median(finite) if finite else math.nan,
            "mean_actions": statistics.fmean(r["actions"] for r in clean) if clean else math.nan,
        }

    def num(x: float, fmt: str) -> str:
        return "-" if math.isnan(x) else format(x, fmt)

    # a side-by-side table is only fair when every model met the same trials
    keys = {m: {(r["procedure"], r["level"], r["seed"], r["perturbation"])
                for r in rows if r["model"] == m} for m in models}
    unmatched = len({frozenset(k) for k in keys.values()}) > 1

    lines = [
        "# Evaluation results", "",
        (f"{len(rows)} trials over {len({(r['procedure'], r['level'], r['seed']) for r in rows})}"
         " matched scenes (dev procedures)."), "",
        *([("**Warning: the models were not run on the same trials, so the rows are not directly"
             " comparable.** Re-run them with the same options.")
           + " Trials per model: " + ", ".join(f"{m} {len(k)}" for m, k in keys.items()), ""]
          if unmatched else []),
        "## Success rate, unperturbed", "",
        "| Model | " + " | ".join(levels) + " | All | Under perturbation |",
        "|---|" + "---|" * (len(levels) + 2),
    ]
    for m in models:
        cells = [pct(pick(m, False, lv)) for lv in levels]
        lines.append(f"| {m} | " + " | ".join(cells)
                     + f" | {pct(pick(m, False))} | {pct(pick(m, True))} |")
    kinds = sorted({r["perturbation"] for r in rows} - {"none"})
    if kinds:
        lines += ["", "## Success rate under each perturbation", "",
                  "| Perturbation | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        lines += [f"| {k} | " + " | ".join(pct([r for r in pick(m, True) if r["perturbation"] == k])
                                           for m in models) + " |" for k in kinds]
    lines += ["", "## Final state, unperturbed", "",
              "| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |",
              "|---|---|---|---|"]
    for m in models:
        s = summary[m]
        cm = s["median_landmark_err_m"] * 100
        lines.append(f"| {m} | {num(s['mean_iou'], '.3f')} | {num(cm, '.1f')} "
                     f"| {num(s['mean_actions'], '.1f')} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    (root / "summary.json").write_text(json.dumps({"matched": not unmatched, "models": summary},
                                                  indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", action="append", default=[],
                    help="built-in name or module:factory; repeat for several models")
    ap.add_argument("--quick", action="store_true", help="L0, seed 0, no perturbations")
    ap.add_argument("--procedures", nargs="+", help="dev procedures to run (default: all)")
    ap.add_argument("--levels", nargs="+", help="levels to run (default: experiment.yaml)")
    ap.add_argument("--backend", choices=("grid", "softgym"), default="grid")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--combine", action="store_true",
                    help="after running (or alone), rebuild the table over every model in --out")
    args = ap.parse_args(argv)
    if not args.policy and not args.combine:
        ap.error("give at least one --policy, or --combine")

    failures = []
    if args.policy:
        quick = {"levels": ["L0"], "seeds": [0], "perturbations": []} if args.quick else {}
        if args.levels:
            quick["levels"] = args.levels
        t0 = time.perf_counter()
        res = run_eval([resolve(p) for p in args.policy], procedures=args.procedures,
                       backend=args.backend, **quick)
        for path in write_results(res, args.out):
            print(f"wrote {path}")
        print(f"{len(res.rows)} trials in {time.perf_counter() - t0:.0f}s")
        failures = res.failures
        for failure in failures:
            print(f"  FAIL {failure}")

    if args.combine:
        summary = combine(args.out)
        for m, s in summary.items():
            perturbed = "-" if math.isnan(s["success_perturbed"]) else f"{s['success_perturbed']:.0%}"
            print(f"{m:12s} success {s['success']:.0%}  perturbed {perturbed}  ({s['trials']} trials)")
        print(f"table -> {args.out / 'summary.md'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
