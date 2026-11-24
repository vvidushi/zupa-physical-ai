"""Data loaders. The zero-update constraint and 80/10/10 sealed-test isolation are enforced here, in code.

Rule 1: a loader asked for a held-out procedure or sealed test episode in a training split RAISES.
Rule 2: every loader returns the shared schema types or verified Gold Parquet records.
Rule 3: GPU Lab trainers read staged Azure Blob releases (`prod/dev-v1/` with `READY.json`)
        and may randomly resample 80% train / 10% val by `garment_group` within the 90% dev pool.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import yaml

from zupa.interfaces.schema import Demo, Episode

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_PATH = REPO_ROOT / "configs" / "splits.yaml"


class HeldOutLeakError(RuntimeError):
    """Raised when a held-out procedure or sealed test split is requested for training."""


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


def load_warehouse_dev_splits(
    prod_dir: Path,
    seed: int | None = None,
    val_frac_of_dev: float = 1.0 / 9.0,
) -> tuple[list[dict], list[dict]]:
    """Load the 90% trainable dev pool from a staged Azure Blob Gold release (`prod/<release_id>/`).

    Enforces:
      - `READY.json` exists and `ready == True`
      - Zero `test` / `sealed` rows anywhere in `release_member.parquet`
      - Disjoint `garment_group`s between `train` and `val`
      - If `seed` is provided, randomly resamples ~80% train / ~10% val (8:1 within the 90% dev pool)
        by `garment_group` so trainers can randomize train/val without ever touching the 10% sealed test set.
    """
    import pyarrow.parquet as pq

    ready_path = prod_dir / "READY.json"
    if not ready_path.is_file():
        raise FileNotFoundError(f"Release not ready: missing {ready_path}")
    ready = json.loads(ready_path.read_text())
    if ready.get("ready") is not True:
        raise RuntimeError(f"Release {prod_dir} is not marked ready")

    members = pq.read_table(prod_dir / "catalog/release_member.parquet").to_pylist()
    bad_splits = {m["split"] for m in members} - {"train", "val"}
    if bad_splits:
        raise HeldOutLeakError(f"Forbidden split(s) {sorted(bad_splits)} found in prod release_member!")
    assert_not_heldout([m["procedure_id"] for m in members], split="train")

    if seed is None:
        train = [m for m in members if m["split"] == "train"]
        val = [m for m in members if m["split"] == "val"]
    else:
        groups = sorted({m["garment_group"] for m in members})
        rng = np.random.default_rng(seed)
        perm = [groups[i] for i in rng.permutation(len(groups))]
        n_val = max(1, round(val_frac_of_dev * len(perm))) if len(perm) > 1 else 0
        val_groups = set(perm[:n_val])
        train = [m for m in members if m["garment_group"] not in val_groups]
        val = [m for m in members if m["garment_group"] in val_groups]

    overlap = {m["garment_group"] for m in train} & {m["garment_group"] for m in val}
    if overlap:
        raise HeldOutLeakError(f"garment_group leakage between train and val: {sorted(overlap)}")
    return train, val


def load_demo(procedure_id: str, take: int = 0) -> Demo:
    """Load the single demonstration used as one-shot context."""
    raise NotImplementedError("Stage release from Azure Blob via azure_blob_warehouse.py stage-local")


def load_episodes(split: str, procedures: list[str] | None = None) -> Iterator[Episode]:
    """Training tuples. Refuses held-out procedures for train/val splits."""
    procedures = procedures or dev_procedures()
    assert_not_heldout(procedures, split)
    raise NotImplementedError("Stage release from Azure Blob via azure_blob_warehouse.py stage-local")


def load_dsl_pairs(split: str, prod_dir: Path | None = None) -> Iterator[tuple]:
    """Load Model 3 (visual_programs + skill_steps) pairs from a staged Gold release."""
    import pyarrow.parquet as pq

    if split not in ("train", "val"):
        raise HeldOutLeakError(f"load_dsl_pairs only accepts train|val, got {split!r}")
    if prod_dir is None:
        raise FileNotFoundError("Pass prod_dir pointing to staged Azure Blob release (prod/dev-v1)")
    vp_path = prod_dir / split / "visual_programs/part-000.parquet"
    for row in pq.read_table(vp_path).to_pylist():
        yield row["bundle_key"], row["dsl_program"]
