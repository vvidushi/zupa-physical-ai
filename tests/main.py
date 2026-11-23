"""Unified test runner for ZUPA test suites.

Examples:
    python tests/main.py                    # run all test suites
    python tests/main.py --suite eval       # run only tests/eval/
    python tests/main.py --suite data -v    # run tests/data/ with verbose pytest output
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

SUITES = {
    "all": TESTS_DIR,
    "data": TESTS_DIR / "data",
    "pipeline": TESTS_DIR / "pipeline",
    "envs": TESTS_DIR / "envs",
    "eval": TESTS_DIR / "eval",
    "models": TESTS_DIR / "models",
    "perception": TESTS_DIR / "perception",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tests/main.py",
        description="Run ZUPA pytest suites by domain.",
    )
    parser.add_argument(
        "--suite", "-s",
        choices=tuple(SUITES),
        default="all",
        help="Test suite to run (default: all).",
    )
    args, pytest_args = parser.parse_known_args(argv)

    target = SUITES[args.suite]
    cmd = [sys.executable, "-m", "pytest", str(target), *pytest_args]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
