"""Run DITTO's Table II evaluation with the paper's protocol (298-66).

Wraps the upstream script scripts/eval/evaluate_relative_poses_between_trajectories.py
without editing it. Two differences from the upstream defaults, both documented
in the upstream README ("Additions/Changes from the accepted paper"):

1. Metric. The paper compares trajectories per timestep (Euclidean distance and
   axis-angle rotation), which is eval_trajectories_3d_old. Upstream's script now
   calls eval_trajectories_3d (closest-point, both directions). The result file
   uses the OLD metric; the NEW metric is recorded alongside in pairs.jsonl.
2. Task grouping. The paper merged tennisball_cup (5 episodes); upstream splits it
   into tennisball_cup_laying / tennisball_cup_upright. Here both map to one group.

Usage (from the upstream checkout, same flags as the upstream script):
    python ditto_baseline/evaluate_paper_protocol.py --base-path ... --output-dir ... --logging-file ...
Smoke test on one task only: DITTO_ONLY_TASKS=tennisball_cup
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import tyro

import DITTO.data as ditto_data
import DITTO.eval as ditto_eval

UPSTREAM = Path(os.environ.get("DITTO_UPSTREAM", Path.home() / "zupa-physical-ai/data/raw/ditto_upstream"))
SCRIPT = UPSTREAM / "scripts/eval/evaluate_relative_poses_between_trajectories.py"
MERGE = {"tennisball_cup_laying": "tennisball_cup", "tennisball_cup_upright": "tennisball_cup"}
ONLY_TASKS = [t for t in os.environ.get("DITTO_ONLY_TASKS", "").split(",") if t]


def _output_dir() -> Path:
    argv = sys.argv
    for flag in ("--output-dir", "--output_dir"):
        if flag in argv:
            return Path(argv[argv.index(flag) + 1])
    return Path.cwd()


OUT_DIR = _output_dir()
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAIRS = (OUT_DIR / "pairs.jsonl").open("a")

_orig_get_all_runs = ditto_data.get_all_runs
_orig_new_metric = ditto_eval.eval_trajectories_3d
_orig_old_metric = ditto_eval.eval_trajectories_3d_old


def get_all_runs(*args, **kwargs):
    if kwargs.get("only_keywords"):
        kwargs["only_keywords"] = [MERGE.get(k, k) for k in kwargs["only_keywords"]]
    runs = _orig_get_all_runs(*args, **kwargs)
    if ONLY_TASKS:
        runs = [r for r in runs if any(t in str(r) for t in ONLY_TASKS)]
    return runs


def paper_metric(poses_live, poses_warped):
    """Return the paper's per-timestep metric; log both metrics for this comparison."""
    caller = inspect.currentframe().f_back.f_locals  # process_episode()
    method = getattr(caller.get("method"), "name", str(caller.get("method")))
    old_t, old_r = _orig_old_metric(poses_live, poses_warped)
    new_t, new_r = _orig_new_metric(poses_live, poses_warped)
    PAIRS.write(json.dumps({
        "demo": str(caller.get("demo_run_path")), "live": str(caller.get("live_run_path")),
        "method": method,
        "old_trans": [float(x) for x in old_t], "old_rot": [float(x) for x in old_r],
        "new_trans": [float(x) for x in np.asarray(new_t)], "new_rot": [float(x) for x in np.asarray(new_r)],
    }) + "\n")
    PAIRS.flush()
    return np.asarray(old_t), np.asarray(old_r)


ditto_data.get_all_runs = get_all_runs
ditto_eval.eval_trajectories_3d = paper_metric

spec = importlib.util.spec_from_file_location("ditto_table_ii_upstream", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)  # binds the patched functions at import time

if __name__ == "__main__":
    tyro.cli(module.main)
