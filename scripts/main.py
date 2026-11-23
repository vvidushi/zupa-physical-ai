"""Unified CLI entrypoint for ZUPA scripts.

Examples:
    python scripts/main.py smoke --quick
    python scripts/main.py eval label-success
    python scripts/main.py train --model 1
    python scripts/main.py train --model 3 --dry-run
    python scripts/main.py data download bifold
    python scripts/main.py data ingest vrfolding
    python scripts/main.py data audit
    python scripts/main.py data build-release
    python scripts/main.py data plot-vrfolding
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

DOWNLOAD_SOURCES = {
    "bifold": SCRIPTS_DIR / "data" / "download_bifold.py",
    "flatnfold": SCRIPTS_DIR / "data" / "download_flatnfold.py",
    "vrfolding": SCRIPTS_DIR / "data" / "download_vrfolding.py",
}

INGEST_SOURCES = {
    "bifold": SCRIPTS_DIR / "data" / "ingest_bifold.py",
    "vrfolding": SCRIPTS_DIR / "data" / "ingest_vrfolding.py",
    "flatnfold": SCRIPTS_DIR / "data" / "ingest_flatnfold.py",
    "softgym": SCRIPTS_DIR / "data" / "ingest_softgym.py",
    "folddemo60": SCRIPTS_DIR / "data" / "ingest_folddemo60.py",
}


def run_script(script_path: Path, extra_args: list[str]) -> int:
    if not script_path.is_file():
        print(f"Script not found: {script_path}", file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, str(script_path), *extra_args]).returncode


def run_notebook(nb_path: Path) -> int:
    if not nb_path.is_file():
        print(f"Notebook not found: {nb_path}", file=sys.stderr)
        return 1
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook", "--execute", "--inplace", str(nb_path),
    ]
    return subprocess.run(cmd).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/main.py",
        description="Unified entrypoint for ZUPA evaluation, training, and data scripts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Smoke test
    sub.add_parser("smoke", help="Run Gate 1 smoke test (forwards extra args to smoke_test.py).")

    # 2. Evaluation tools
    eval_p = sub.add_parser("eval", help="Evaluation and labeling tools.")
    eval_sub = eval_p.add_subparsers(dest="eval_cmd", required=True)
    eval_sub.add_parser("label-success", help="Run success labeling tool (scripts/eval/label_success.py).")

    # 3. Model training
    train_p = sub.add_parser("train", help="Run model training by model number.")
    train_p.add_argument(
        "--model", "-m", choices=("1", "3"), required=True,
        help="Model number to train (1 = Model_1/train_m1_tiny.ipynb, 3 = Model_3/train_m3_lora.py).",
    )

    # 4. Data acquisition, audit, release & ingestion
    data_p = sub.add_parser("data", help="Data download, audit, release, and ingestion commands.")
    data_sub = data_p.add_subparsers(dest="data_cmd", required=True)

    dl_p = data_sub.add_parser("download", help="Download or verify a dataset.")
    dl_p.add_argument("source", choices=tuple(DOWNLOAD_SOURCES), help="Dataset source name.")

    ingest_p = data_sub.add_parser("ingest", help="Ingest a dataset into data/processed/.")
    ingest_p.add_argument("source", choices=tuple(INGEST_SOURCES), help="Dataset source name.")

    data_sub.add_parser("audit", help="Audit 298-80 T-shirt sources.")
    data_sub.add_parser("build-release", help="Build 298-80 T-shirt release.")
    data_sub.add_parser("plot-vrfolding", help="Plot VR-Folding sample trajectory.")

    args, extra = parser.parse_known_args(argv)

    if args.command == "smoke":
        return run_script(SCRIPTS_DIR / "smoke_test.py", extra)

    if args.command == "eval":
        if args.eval_cmd == "label-success":
            return run_script(SCRIPTS_DIR / "eval" / "label_success.py", extra)

    if args.command == "train":
        if args.model == "1":
            return run_notebook(SCRIPTS_DIR / "Model_1" / "train_m1_tiny.ipynb")
        if args.model == "3":
            return run_script(SCRIPTS_DIR / "Model_3" / "train_m3_lora.py", extra)

    if args.command == "data":
        if args.data_cmd == "download":
            return run_script(DOWNLOAD_SOURCES[args.source], extra)
        if args.data_cmd == "ingest":
            return run_script(INGEST_SOURCES[args.source], extra)
        if args.data_cmd == "audit":
            return run_script(SCRIPTS_DIR / "data" / "audit_298_80_tshirt_sources.py", extra)
        if args.data_cmd == "build-release":
            return run_script(SCRIPTS_DIR / "data" / "build_298_80_release.py", extra)
        if args.data_cmd == "plot-vrfolding":
            return run_script(SCRIPTS_DIR / "data" / "plot_vrfolding_sample.py", extra)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
