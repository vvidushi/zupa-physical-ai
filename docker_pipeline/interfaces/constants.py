"""Shared constants. Changing anything here invalidates cross-model comparability.

Every value in this file is part of the experimental contract. If you change one,
every model must be retrained and every prior TrialRecord is void.
"""

# --- Landmark vocabulary (FROZEN, Phase 1.1) -------------------------------
LANDMARK_NAMES: tuple[str, ...] = (
    "collar",
    "shoulder_L", "shoulder_R",
    "sleeve_L_cuff", "sleeve_R_cuff",
    "hem_L", "hem_R",
    "corner_TL", "corner_TR", "corner_BL", "corner_BR",
    "centerline",
)
FOLD_LINE_PREFIX = "fold_line_"   # fold_line_0, fold_line_1, ...

# --- Observation spec ------------------------------------------------------
CAMERA_IDS: tuple[str, ...] = ("cam_front", "cam_top", "cam_side")
IMAGE_HW: tuple[int, int] = (480, 640)

# --- Demonstration spec ----------------------------------------------------
DEMO_FRAMES: int = 11   # T, matches DITTO's subsampling

# --- Action spec -----------------------------------------------------------
ACTION_CHUNK: int = 16        # H, shared by Model 1 and Model 2
MAX_D_POS: float = 0.05       # metres per step
MAX_D_ROT: float = 0.15       # radians per step

# --- Success thresholds (Phase 1.2 -- VALIDATE BEFORE USE) -----------------
# TODO(Phase 1.2): set these by hand-labelling 30 episodes and requiring
# >=90% agreement between success() and human judgement.
SUCCESS_IOU_TAU: float = 0.75
SUCCESS_LANDMARK_EPS: float = 0.03   # metres
