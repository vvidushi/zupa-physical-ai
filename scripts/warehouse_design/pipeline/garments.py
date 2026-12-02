"""Garment keys and the garment-level 80/10/10 split (298-80 / 298-91).

Every episode carries a ``garment_group`` of the form ``<family>|<category>|<instance>``.
All episodes of one group land in one split, so the same physical garment never
appears in two splits. Flat'n'Fold human and robot takes of the same named garment
share a group (``flatnfold|sstshirt|grey``).

Assignments are made once and frozen in the ledger: a rerun, or a later run that
adds garments, never moves an already assigned garment to another split. New garments
fill each stratum (family + category) towards 80/10/10, in a deterministic hash order.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

SPLIT_SEED = "zupa-gpu-pipeline-v1"
SPLITS = ("train", "val", "test_sealed")
VAL_FRAC = 0.1
TEST_FRAC = 0.1
MIN_GROUPS_FOR_HOLDOUT = 3     # a stratum with fewer garments goes to train only

# Ported from zupa/pipeline/garments.py (0129f1f): "lp_sstshirt_grey_3" -> sstshirt, grey.
_FNF_GARMENT = re.compile(r"(?:^|_)(sstshirt|lstshirt|ssshirt|lsshirt|napkin|sweater)_([a-z0-9]+)")


def flatnfold_group(session: str) -> str:
    """Garment group of a Flat'n'Fold session folder (human or robot)."""
    m = _FNF_GARMENT.search(session.lower())
    if m is None:
        raise ValueError(f"Cannot identify the garment in Flat'n'Fold session {session!r}")
    category, instance = m.groups()
    return f"flatnfold|{category}|{instance}"


def stratum(group: str) -> str:
    return "|".join(group.split("|")[:2])


def _order(group: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{group}".encode()).hexdigest()


def _targets(n: int) -> dict[str, int]:
    if n < MIN_GROUPS_FOR_HOLDOUT:
        return {"train": n, "val": 0, "test_sealed": 0}
    n_test = max(1, round(n * TEST_FRAC))
    n_val = max(1, round(n * VAL_FRAC))
    return {"train": n - n_test - n_val, "val": n_val, "test_sealed": n_test}


def assign_splits(groups: set[str], existing: dict[str, str]) -> dict[str, str]:
    """Splits for the groups not yet in ``existing``; ``existing`` is never changed."""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for g in groups | set(existing):
        by_stratum[stratum(g)].append(g)
    new: dict[str, str] = {}
    for _, members in sorted(by_stratum.items()):
        fresh = sorted((g for g in members if g not in existing), key=_order)
        if not fresh:
            continue
        have = defaultdict(int)
        for g in members:
            if g in existing:
                have[existing[g]] += 1
        want = _targets(len(members))
        need = {s: max(0, want[s] - have[s]) for s in SPLITS}
        for g in fresh:
            s = next((s for s in ("test_sealed", "val") if need[s] > 0), "train")
            need[s] -= 1
            new[g] = s
    return new


def check_no_straddle(rows: list[dict]) -> None:
    """Raise if any garment_group appears in more than one split."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        seen[r["garment_group"]].add(r["split"])
    bad = {g: sorted(s) for g, s in seen.items() if len(s) > 1}
    if bad:
        raise AssertionError(f"garment_group in more than one split: {bad}")
