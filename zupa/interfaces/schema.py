"""The data contract. Nothing reaches a model except through these types.

Phase 1.1 of the workflow. No model code may be written until this module is
merged and Gate 1 passes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Level = Literal["L0", "L1", "L2", "L3"]


@dataclass(frozen=True)
class Landmark:
    """A named point on the garment.

    `visible` must be honest: self-occlusion is the most common perception
    failure in this project, and models need to see "hidden" rather than a
    silently wrong coordinate.
    """
    xyz: np.ndarray           # (3,) world frame, metres
    uv: np.ndarray            # (2,) pixel coords in the reference camera
    visible: bool
    confidence: float = 1.0


@dataclass
class Obs:
    """One synchronized observation from the workcell or simulator."""
    rgb: dict[str, np.ndarray]        # {cam_id: (H, W, 3) uint8}
    depth: dict[str, np.ndarray]      # {cam_id: (H, W) float32, metres}
    cam_K: dict[str, np.ndarray]      # {cam_id: (3, 3)} intrinsics
    cam_T: dict[str, np.ndarray]      # {cam_id: (4, 4)} extrinsics, world frame
    garment_mask: np.ndarray          # (H, W) uint8
    landmarks: dict[str, Landmark]
    t: float                          # seconds since episode start


@dataclass(frozen=True)
class Action:
    """End-effector delta pose plus gripper.

    Deliberately NOT joint space: Model 3's claim is cross-embodiment
    grounding, which joint-space actions would make untestable.
    """
    d_pos: np.ndarray     # (3,) metres, clipped to MAX_D_POS
    d_rot: np.ndarray     # (3,) axis-angle, clipped to MAX_D_ROT
    gripper: float        # [0, 1], 0 = open


@dataclass
class Demo:
    """The single human demonstration supplied at inference time.

    This is the ONLY information about the test procedure a model may use,
    and it may never produce a gradient update.
    """
    procedure_id: str
    take: int
    frames: list[Obs]             # length == DEMO_FRAMES
    source: str                   # "folddemo60" | "vrfolding" | "flatnfold"
    garment_id: str | None = None
    # Optional demonstrator hand/gripper track, one row per frame (None if not recorded).
    # Models that ignore it are unaffected; DITTO needs it to replay the carry.
    hand_pos: np.ndarray | None = None    # (len(frames), 3) world frame, metres
    hand_grip: np.ndarray | None = None   # (len(frames),) 0 = open, 1 = closed


@dataclass
class Step:
    obs: Obs
    action: Action


@dataclass
class Episode:
    """A training tuple: demo context + the rollout that followed."""
    demo: Demo
    steps: list[Step]
    procedure_id: str
    garment_id: str
    seed: int
    source: str                   # "softgym" | "so101_teleop"


@dataclass
class Perturbation:
    """A controlled disturbance injected mid-execution (Phase 8)."""
    kind: Literal[
        "grasp_slip", "cloth_displacement", "partial_fold_reversal",
        "fabric_bunching", "landmark_occlusion",
    ]
    at_step: int
    magnitude: float = 1.0


@dataclass
class TrialRecord:
    """One evaluation trial. Produced by the harness, consumed by analysis.

    Matched trials: (procedure_id, level, seed) fully determines the initial
    state, so all five conditions face an identical scene.
    """
    model_name: str
    procedure_id: str
    level: Level
    seed: int
    perturbation: Perturbation | None

    steps: list[Step] = field(default_factory=list)
    success: bool | None = None
    final_iou: float | None = None
    landmark_error: float | None = None

    wall_time_s: float = 0.0
    action_count: int = 0
    replan_count: int = 0
    regrasp_count: int = 0

    # Filled during Phase 9 failure taxonomy. Left empty by the harness.
    failure_label: str | None = None
    failure_stage: str | None = None
    recovery_attempted: bool = False
    recovery_succeeded: bool = False
