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
    """Bimanual 14-D end-effector delta pose plus gripper (Left [0:7] + Right [7:14]).

    Left-arm fields (`d_pos`, `d_rot`, `gripper`) are required; right-arm fields
    default to zero so single-arm callers remain backward-compatible.
    """
    d_pos: np.ndarray                                                    # (3,) left arm metres, clipped to MAX_D_POS
    d_rot: np.ndarray                                                    # (3,) left arm axis-angle, clipped to MAX_D_ROT
    gripper: float                                                       # [0, 1] left gripper, 0 = open
    right_d_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    right_d_rot: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    right_gripper: float = 0.0                                           # [0, 1] right gripper, 0 = open


@dataclass
class Demo:
    """The single human demonstration supplied at inference time.

    This is the ONLY information about the test procedure a model may use,
    and it may never produce a gradient update.
    """
    procedure_id: str
    take: int
    frames: list[Obs]             # length == DEMO_FRAMES
    source: str                   # "folddemo60" | "vrfolding" | "flatnfold" | "softgym"
    garment_id: str | None = None
    episode_id: str | None = None
    states: np.ndarray | None = None    # (T, 15) full bimanual trajectory [L(7), R(7), t_norm]
    actions: np.ndarray | None = None   # (T-1, 14) full bimanual actions [L(7), R(7)]
    fps: float | None = None
    landmarks: dict[str, Landmark] | None = None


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
