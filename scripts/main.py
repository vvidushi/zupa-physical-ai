"""Unified CLI entrypoint for ZUPA scripts.

All runnable scripts in the repository live under scripts/:
  - scripts/smoke_test.py
  - scripts/eval/label_success.py
  - scripts/Model_1/train_m1_tiny.ipynb
  - scripts/Model_3/train_m3_lora.py
  - scripts/ditto_baseline/
  - scripts/warehouse_design/

Examples:
    python scripts/main.py smoke --quick
    python scripts/main.py eval label-success
    python scripts/main.py train --model 1
    python scripts/main.py train --model 3 --dry-run
    python scripts/main.py ditto analyze
    python scripts/main.py warehouse build
    python scripts/main.py warehouse analyse
    python scripts/main.py warehouse azure verify --release dev-v1
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

DITTO_SCRIPTS = {
    "analyze": SCRIPTS_DIR / "ditto_baseline" / "analyze_results.py",
    "analyze-paper": SCRIPTS_DIR / "ditto_baseline" / "analyze_paper_protocol.py",
    "evaluate-paper": SCRIPTS_DIR / "ditto_baseline" / "evaluate_paper_protocol.py",
    "summarize": SCRIPTS_DIR / "ditto_baseline" / "summarize_results.py",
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
        description="Unified entrypoint for ZUPA evaluation, training, baseline, and warehouse scripts.",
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

    # 4. DITTO baseline scripts
    ditto_p = sub.add_parser("ditto", help="Run DITTO baseline evaluation/analysis scripts.")
    ditto_p.add_argument("action", choices=tuple(DITTO_SCRIPTS), help="DITTO script to run.")

    # 5. Serverless warehouse (Stage + Gold + Azure)
    wh_p = sub.add_parser("warehouse", help="Run warehouse build, Drive analysis, or Azure Blob commands.")
    wh_sub = wh_p.add_subparsers(dest="wh_cmd", required=True)
    wh_sub.add_parser("build", help="Build Stage & Gold (80/10/10 sealed test) via warehouse_stage_and_gold.ipynb.")
    wh_sub.add_parser("analyse", help="Verify & analyse Stage & Gold via analyse_stage_and_prod_from_drive.ipynb.")
    wh_sub.add_parser("azure", help="Run Azure Blob warehouse CLI (forwards extra args to azure_blob_warehouse.py).")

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

    if args.command == "ditto":
        return run_script(DITTO_SCRIPTS[args.action], extra)

    if args.command == "warehouse":
        if args.wh_cmd == "build":
            return run_notebook(SCRIPTS_DIR / "warehouse_design" / "local_sample" / "warehouse_stage_and_gold.ipynb")
        if args.wh_cmd == "analyse":
            return run_notebook(SCRIPTS_DIR / "warehouse_design" / "local_sample" / "analyse_stage_and_prod_from_drive.ipynb")
        if args.wh_cmd == "azure":
            return run_script(SCRIPTS_DIR / "warehouse_design" / "azure_warehouse" / "azure_blob_warehouse.py", extra)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
