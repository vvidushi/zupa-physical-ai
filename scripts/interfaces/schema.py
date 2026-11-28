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
class HandTrack:
    """One hand's path through a demonstration, at every recorded step.

    Not limited to the ``DEMO_FRAMES`` camera frames: a trajectory-transfer
    model (DITTO) copies where each hand went and when it grabbed or let go.
    Row ``i`` of every array is the same instant ``t[i]``; ``Obs.t`` of the
    demo frames lines up with ``t``.
    """
    t: np.ndarray                 # (T,) seconds since the demo started, increasing
    pos: np.ndarray               # (T, 3) fingertip / pinch point, world frame, metres
    rot: np.ndarray               # (T, 3) axis-angle, world frame (zeros where the source has none)
    gripper: np.ndarray           # (T,) [0, 1], 0 = open

    def __post_init__(self) -> None:
        n = len(self.t)
        if n == 0 or np.any(np.diff(self.t) < 0):
            raise ValueError("HandTrack.t must be non-empty and increasing")
        if self.pos.shape != (n, 3) or self.rot.shape != (n, 3) or self.gripper.shape != (n,):
            raise ValueError(f"HandTrack arrays must have {n} rows: pos (T, 3), rot (T, 3), "
                             f"gripper (T,); got {self.pos.shape}, {self.rot.shape}, "
                             f"{self.gripper.shape}")


@dataclass
class Demo:
    """The single human demonstration supplied at inference time.

    This is the ONLY information about the test procedure a model may use,
    and it may never produce a gradient update.

    ``hands`` is optional: ``{"left": HandTrack, "right": HandTrack}`` when the
    source records hand motion (the simulator always does). Models that only
    read ``frames`` can ignore it.
    """
    procedure_id: str
    take: int
    frames: list[Obs]             # length == DEMO_FRAMES
    source: str                   # "folddemo60" | "vrfolding" | "flatnfold" | "softgym"
    garment_id: str | None = None
    hands: dict[str, HandTrack] | None = None   # {"left", "right"}; None when not recorded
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
