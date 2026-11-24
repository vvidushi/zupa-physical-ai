"""Summarize LoFTR/no-CNOS errors from locally generated DITTO result YAML."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml


def numbers(value: object) -> list[float]:
    if isinstance(value, np.ndarray):
        return numbers(value.tolist())
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in numbers(item)]
    if isinstance(value, (int, float, np.number)) and math.isfinite(float(value)):
        return [float(value)]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # The authors' yaml.dump may contain NumPy tags. Load only the result file
    # produced locally by their evaluation script, never a downloaded YAML file.
    with args.results.open() as stream:
        runs = yaml.load(stream, Loader=yaml.UnsafeLoader)
    if not isinstance(runs, dict) or not runs:
        raise SystemExit("Results are empty; inspect evaluation.log")

    method = "loftr_ransac"
    published = {"rotation_rad": 0.2226, "translation_m": 0.0387}
    summary: dict[str, object] = {"method": method, "episode_count": len(runs)}
    for key, label in (("rotation_error", "rotation_rad"),
                       ("translation_error", "translation_m")):
        values = [number for run in runs.values() if isinstance(run, dict)
                  for number in numbers(run.get(f"{method}/{key}", []))]
        if not values:
            raise SystemExit(f"No {method}/{key} values found; inspect evaluation.log")
        mean = float(np.mean(values))
        summary[label] = {"count": len(values), "mean": mean,
                          "published": published[label],
                          "difference": mean - published[label]}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
