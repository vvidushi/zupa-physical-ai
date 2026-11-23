"""Gate 1 (298-60): a random and a scripted policy run end to end through the harness.

For every matched key (procedure, level, seed) on the dev split:

  target  the scripted fold's final state on that exact scene -> the FoldTemplate
  demo    the scripted fold on another scene of the same procedure
          (seed + DEMO_SEED_OFFSET), so no policy is shown its own test scene

Both policies then run on the identical scene, and once more under each
perturbation kind. The target is the expert's own result, so the scripted
policy is an oracle here: Gate 1 checks the pipeline, not the success
thresholds (those are validated on hand-labelled episodes in 298-77).

Pass criteria
  1. every trial returns a complete TrialRecord with finite metrics
  2. matched trials: every policy starts from the same scene for a key
  3. deterministic: re-running a trial reproduces its record
  4. the success function separates the policies on unperturbed trials:
     scripted >= SCRIPTED_MIN, random <= RANDOM_MAX
  5. only dev procedures are run; held-out ones are refused
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from zupa.envs import make_env
from zupa.envs.scripted import PickPlacePolicy, RandomPolicy, record_demo, template_from_demo
from zupa.eval.harness import run_trial
from zupa.interfaces.loaders import REPO_ROOT, HeldOutLeakError, dev_procedures, heldout_procedures
from zupa.interfaces.schema import Obs, Perturbation, TrialRecord

EXPERIMENT_PATH = REPO_ROOT / "configs" / "experiment.yaml"
DEMO_SEED_OFFSET = 1000
PERTURB_AT_STEP = 10      # early enough that every scripted fold is still mid-execution
SCRIPTED_MIN = 0.95
RANDOM_MAX = 0.05
CSV_FIELDS = (
    "model", "procedure", "level", "seed", "perturbation", "success", "final_iou",
    "landmark_err_m", "actions", "wall_s", "scene",
)


def load_experiment() -> dict:
    with open(EXPERIMENT_PATH) as f:
        return yaml.safe_load(f)


def scene_hash(obs: Obs) -> str:
    """Fingerprint of a starting scene: top-view mask plus landmark positions."""
    h = hashlib.sha1(np.ascontiguousarray(obs.garment_mask).tobytes())
    for name in sorted(obs.landmarks):
        h.update(name.encode())
        h.update(np.round(obs.landmarks[name].xyz, 6).tobytes())
    return h.hexdigest()[:12]


def policies(seed: int) -> list:
    return [PickPlacePolicy(), RandomPolicy(seed=seed)]


def row(rec: TrialRecord) -> dict:
    p = rec.perturbation
    return {
        "model": rec.model_name, "procedure": rec.procedure_id, "level": rec.level,
        "seed": rec.seed, "perturbation": p.kind if p else "none", "success": bool(rec.success),
        "final_iou": round(rec.final_iou, 4), "landmark_err_m": round(rec.landmark_error, 4),
        "actions": rec.action_count, "wall_s": round(rec.wall_time_s, 3),
        "scene": scene_hash(rec.steps[0].obs) if rec.steps else "",
    }


@dataclass
class GateResult:
    rows: list[dict] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def rate(self, model: str, perturbed: bool = False, level: str | None = None) -> float:
        hits = [r["success"] for r in self.rows if r["model"] == model
                and (r["perturbation"] != "none") == perturbed
                and (level is None or r["level"] == level)]
        return sum(hits) / len(hits) if hits else float("nan")


def run_gate1(procedures: list[str] | None = None, levels: list[str] | None = None,
              seeds: list[int] | None = None, perturbations: list[str] | None = None,
              max_steps: int | None = None, backend: str = "grid", log=print) -> GateResult:
    cfg = load_experiment()
    procedures = procedures or dev_procedures()
    levels = levels or cfg["levels"]
    seeds = cfg["seeds"] if seeds is None else seeds
    perturbations = cfg["perturbations"] if perturbations is None else perturbations
    max_steps = max_steps or cfg["max_steps"]

    leaked = sorted(set(procedures) & set(heldout_procedures()))
    if leaked:
        raise HeldOutLeakError(f"Gate 1 runs on dev procedures only; refused {leaked}.")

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
                    for policy in policies(seed):
                        rec = run_trial(policy, env, demo, pid, level, seed, target,
                                        perturbation=pert, max_steps=max_steps)
                        out.failures += _check_record(rec)
                        keyed.append(row(rec))
                scenes = {r["scene"] for r in keyed}
                if len(scenes) != 1:
                    out.failures.append(f"{pid}/{level}/{seed}: policies started from "
                                        f"{len(scenes)} different scenes")
                out.rows += keyed
                done = {r["model"]: r["success"] for r in keyed if r["perturbation"] == "none"}
                log(f"{pid:24s} {level} seed {seed}: " + "  ".join(
                    f"{m}={'ok' if s else 'fail'}" for m, s in done.items()))

        # determinism: the first key of each procedure, re-run from scratch
        level, seed = levels[0], seeds[0]
        target = template_from_demo(record_demo(env, pid, level, seed))
        demo = record_demo(env, pid, level, seed + DEMO_SEED_OFFSET)
        for policy in policies(seed):
            again = row(run_trial(policy, env, demo, pid, level, seed, target, max_steps=max_steps))
            first = next(r for r in out.rows if r["model"] == again["model"] and r["procedure"] == pid
                         and r["level"] == level and r["seed"] == seed and r["perturbation"] == "none")
            if {k: v for k, v in again.items() if k != "wall_s"} != \
                    {k: v for k, v in first.items() if k != "wall_s"}:
                out.failures.append(f"{pid}/{level}/{seed}: {again['model']} is not deterministic")
    env.close()

    scripted, random = out.rate("scripted"), out.rate("random")
    if not scripted >= SCRIPTED_MIN:
        out.failures.append(f"scripted success {scripted:.0%} < {SCRIPTED_MIN:.0%}")
    if not random <= RANDOM_MAX:
        out.failures.append(f"random success {random:.0%} > {RANDOM_MAX:.0%}")
    return out


def _check_record(rec: TrialRecord) -> list[str]:
    key = f"{rec.model_name} {rec.procedure_id}/{rec.level}/{rec.seed}"
    problems = []
    if rec.success is None or rec.final_iou is None or rec.landmark_error is None:
        problems.append(f"{key}: metrics missing")
    # an infinite landmark error is legal: every landmark ended up hidden, which counts as failure
    elif not (0.0 <= rec.final_iou <= 1.0 and rec.landmark_error >= 0.0) or \
            (math.isinf(rec.landmark_error) and rec.success):
        problems.append(f"{key}: metrics out of range (iou {rec.final_iou}, err {rec.landmark_error})")
    if rec.action_count != len(rec.steps) or rec.action_count == 0:
        problems.append(f"{key}: action_count {rec.action_count} vs {len(rec.steps)} steps")
    return problems


def write_report(res: GateResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(res.rows)

    models = sorted({r["model"] for r in res.rows})
    levels = sorted({r["level"] for r in res.rows})
    kinds = sorted({r["perturbation"] for r in res.rows} - {"none"})
    by_kind: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in res.rows:
        by_kind[r["perturbation"]][r["model"]].append(r["success"])

    def pct(xs: list[bool]) -> str:
        return f"{sum(xs) / len(xs):.0%} ({sum(xs)}/{len(xs)})" if xs else "-"

    scenes = len({(r["procedure"], r["level"], r["seed"]) for r in res.rows})
    lines = [
        f"# Gate 1: {'PASS' if res.passed else 'FAIL'}", "",
        f"{len(res.rows)} trials, {scenes} matched scenes.", "",
        "## Success rate, unperturbed", "",
        "| Model | " + " | ".join(levels) + " | All |",
        "|---|" + "---|" * (len(levels) + 1),
    ]
    for m in models:
        cells = [pct([r["success"] for r in res.rows if r["model"] == m and r["level"] == lv
                      and r["perturbation"] == "none"]) for lv in levels]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {pct(by_kind['none'][m])} |")
    if kinds:
        lines += ["", "## Success rate under perturbation", "",
                  "| Perturbation | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        lines += [f"| {k} | " + " | ".join(pct(by_kind[k][m]) for m in models) + " |" for k in kinds]
    if res.failures:
        lines += ["", "## Failures", "", *[f"- {x}" for x in res.failures]]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({
        "passed": res.passed, "trials": len(res.rows), "failures": res.failures,
        "success_unperturbed": {m: res.rate(m) for m in models},
        "success_perturbed": {m: res.rate(m, perturbed=True) for m in models} if kinds else {},
    }, indent=2))
