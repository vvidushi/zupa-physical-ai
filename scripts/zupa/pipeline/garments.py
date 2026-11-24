"""Flat'n'Fold garment keys and the 298-80 garment split, shared by the source index
(scripts/build_298_80_release.py) and the batch pipeline, so both put every named
garment in the same split.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

SPLIT_SEED = "298-80-flatnfold-tshirt-v0.2"
GARMENT_PATTERN = re.compile(
    r"(?:^|_)(sstshirt|lstshirt|ssshirt|lsshirt|napkin|sweater)_([a-z0-9]+)"
)


def garment_key(session_name: str) -> str:
    """Keep different operators/takes of the same named garment together."""
    match = GARMENT_PATTERN.search(session_name)
    if match is None:
        raise ValueError(f"Cannot identify garment from session {session_name!r}")
    return "_".join(match.groups())


def split_garments(keys: set[str]) -> dict[str, str]:
    """Deterministic 60/20/20 split, stratified by garment category."""
    by_category: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_category[key.split("_", 1)[0]].append(key)
    result = {}
    for category, items in sorted(by_category.items()):
        ordered = sorted(items, key=lambda key: hashlib.sha256(
            f"{SPLIT_SEED}:{key}".encode()).hexdigest())
        if len(ordered) < 3:
            raise ValueError(f"Need at least three garments in category {category}")
        n_val = max(1, round(len(ordered) * 0.2))
        n_test = max(1, round(len(ordered) * 0.2))
        if n_val + n_test >= len(ordered):
            raise ValueError(f"No train garments left in category {category}")
        for idx, key in enumerate(ordered):
            result[key] = ("val" if idx < n_val else
                           "test" if idx < n_val + n_test else "train")
    return result
