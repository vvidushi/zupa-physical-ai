"""Types and helpers shared by the pipeline stages and the source adapters."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

TRANSFORM_VERSION = "gpu-pipeline-v2"     # v2: oversized EE steps are split, not quarantined
STATE_DIM = 15            # [L pos 3, L rotvec 3, L grip, R pos 3, R rotvec 3, R grip, t]
ACTION_DIM = 14           # [L dpos 3, L drot 3, L grip, R dpos 3, R drot 3, R grip]

EE_SPACES = ("bimanual_ee_14d", "human_bimanual_14d")   # metric end-effector deltas
JOINT_SPACE = "joint_14d"                               # robot joint commands (AgileX)


@dataclass
class Unit:
    """One episode to fetch. ``record_id`` is stable across runs and machines."""

    record_id: str            # "<source>/<natural id>"
    source: str
    sub_source: str           # human | robot | sim | vr
    procedure_id: str
    garment_group: str        # "<source family>|<category>|<instance>": the split key
    raw_uri: str
    ref: dict[str, Any] = field(default_factory=dict)   # source-specific locator

    @property
    def stratum(self) -> str:
        """Split stratum: source family + garment category."""
        return "|".join(self.garment_group.split("|")[:2])


@dataclass
class Episode:
    """A fetched episode in the shared contract, before validation."""

    states: np.ndarray        # [N+1, STATE_DIM]
    actions: np.ndarray       # [N, ACTION_DIM]
    fps: float
    action_space: str         # one of EE_SPACES or JOINT_SPACE
    backend: str              # human_rgbd | bimanual_real | vr | grid | agilex_arm
    raw_sha256: str           # SHA-256 of the exact raw bytes the episode was built from
    raw_bytes: int
    rgb: np.ndarray | None = None        # [K, 224, 224, 3] uint8 keyframes
    depth: np.ndarray | None = None      # [K, 224, 224] uint16 (mm)
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)  # facts for source-specific checks


class Deferred(Exception):
    """A transient failure (rate limit, network): retry on the next run, don't quarantine."""


class Invalid(Exception):
    """The raw episode cannot be turned into the contract at all: quarantined with this reason."""

    def __init__(self, check_name: str, reason: str, raw_sha256: str = "", raw_bytes: int = 0):
        super().__init__(reason)
        self.check_name, self.reason = check_name, reason
        self.raw_sha256, self.raw_bytes = raw_sha256, raw_bytes


class Source(Protocol):
    name: str
    has_rgb: bool             # whether the source is expected to provide RGB keyframes
    max_workers: int          # parallel fetches; 1 for sources that are not thread-safe

    def units(self, cache: Path) -> list[Unit]: ...

    def fetch(self, unit: Unit) -> Episode: ...


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def short_hash(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def idempotency_key(unit: Unit, raw_sha256: str, transform_version: str = TRANSFORM_VERSION) -> str:
    """Same source episode + same raw bytes + same transform -> same key."""
    return sha256_bytes(f"{unit.source}|{unit.record_id}|{raw_sha256}|{transform_version}".encode())


def episode_id(record_id: str) -> str:
    """Deterministic, so a rerun gives every episode the same id."""
    return f"ep_{short_hash(record_id)}"


def keyframe_index(n: int, k: int) -> np.ndarray:
    """``min(n, k)`` evenly spaced indices into ``n`` frames, first and last included."""
    if n <= 0 or k <= 0:
        return np.zeros(0, dtype=int)
    return np.linspace(0, n - 1, min(n, k)).round().astype(int)


def safe_name(record_id: str) -> str:
    return record_id.replace("/", "__").replace("\\", "__").replace(":", "_")
