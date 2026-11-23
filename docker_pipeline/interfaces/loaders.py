"""Data loaders. The zero-update constraint is enforced here, in code.

Rule 1: a loader asked for a held-out procedure in a training split RAISES.
        Discipline is not a safeguard; this is.
Rule 2: every loader returns the shared schema types. No model-specific
        preprocessing lives in a loader.
Rule 3: caches are content-addressed, so changing preprocessing changes the key.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

from zupa.interfaces.schema import Demo, Episode

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = REPO_ROOT / "configs" / "splits.yaml"
PROCESSED = REPO_ROOT / "data" / "processed"


class HeldOutLeakError(RuntimeError):
    """Raised when a held-out procedure is requested for training."""


def load_splits() -> dict:
    with open(SPLITS_PATH) as f:
        return yaml.safe_load(f)


def dev_procedures() -> list[str]:
    return list(load_splits()["dev"])


def heldout_procedures() -> list[str]:
    return list(load_splits()["heldout"])


def assert_not_heldout(procedure_ids: Iterable[str], split: str) -> None:
    """Guard. Call this at the top of every training-time data path."""
    if split not in ("train", "val"):
        return
    leaked = sorted(set(procedure_ids) & set(heldout_procedures()))
    if leaked:
        raise HeldOutLeakError(
            f"Held-out procedures {leaked} requested with split={split!r}. "
            "The held-out set is opened once, in 298B Phase 7."
        )


def load_demo(procedure_id: str, take: int = 0) -> Demo:
    """Load the single demonstration used as one-shot context.

    Legal for any procedure, including held-out: supplying the demo at
    inference time is the whole point. What is illegal is training on it.
    """
    raise NotImplementedError("Phase 2: implement after FoldDemo-60 ingest")


def load_episodes(split: str, procedures: list[str] | None = None) -> Iterator[Episode]:
    """Training tuples. Refuses held-out procedures for train/val splits."""
    procedures = procedures or dev_procedures()
    assert_not_heldout(procedures, split)
    raise NotImplementedError("Phase 2: implement after SoftGym generation")


def load_dsl_pairs(split: str) -> Iterator[tuple]:
    """(video segment, subgoal sequence) pairs for Model 3. Phase 4.3.

    Reads the jsonl emitted by ``scripts/ingest_bifold.py`` (data/processed/dsl/).
    Yields ``(segment, subgoals)`` where ``subgoals`` is the serialized DSL
    program (list of op dicts, round-trippable via ``DSLProgram.from_dicts``).

    BiFold has no held-out procedures of its own, but the guard is still called
    so this loader obeys the same zero-update contract as the others if a
    procedure_id is ever attached to a pair.
    """
    import json

    dsl_dir = PROCESSED / "dsl"
    if not dsl_dir.exists():
        raise FileNotFoundError(
            f"{dsl_dir} missing. Run: python scripts/ingest_bifold.py --self-test"
        )
    for path in sorted(dsl_dir.glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pair = json.loads(line)
                proc = pair.get("procedure_id")
                if proc is not None:
                    assert_not_heldout([proc], split)
                yield pair.get("segment"), pair.get("subgoals")
