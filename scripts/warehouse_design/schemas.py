"""Typed PyArrow Parquet schemas for the ZUPA serverless warehouse.

Implements the Bronze -> Staging/QC -> Silver -> Gold release layout defined in
docs/original_understanding/Astra/298B_WAREHOUSE_DESIGN.md without DuckDB.
"""
from __future__ import annotations

import pyarrow as pa

# ---------------------------------------------------------------------------
# Lineage & QC tables
# ---------------------------------------------------------------------------

SOURCE_VERSION_SCHEMA = pa.schema([
    ("source_id", pa.string()),
    ("source_name", pa.string()),          # flatnfold | folddemo60 | softgym | ditto_rigid
    ("revision", pa.string()),
    ("license", pa.string()),
    ("upstream_uri", pa.string()),
    ("acquired_at", pa.string()),
])

RAW_ASSET_SCHEMA = pa.schema([
    ("raw_id", pa.string()),
    ("source_id", pa.string()),
    ("take_id", pa.string()),
    ("member_path", pa.string()),          # relative path inside raw-private/ or archive member
    ("bytes", pa.int64()),
    ("raw_sha256", pa.string()),           # exact byte SHA-256 (never a locator hash)
    ("is_sealed", pa.bool_()),             # True -> routed to eval-private only
])

INGEST_EVENT_SCHEMA = pa.schema([
    ("event_id", pa.string()),
    ("idempotency_key", pa.string()),
    ("job_id", pa.string()),
    ("batch_id", pa.string()),
    ("raw_id", pa.string()),
    ("transform_version", pa.string()),
    ("status", pa.string()),               # accepted | quarantined | deferred | unchanged
    ("reason", pa.string()),
    ("bytes_processed", pa.int64()),
    ("timestamp_utc", pa.string()),
])

EPISODE_SCHEMA = pa.schema([
    ("episode_id", pa.string()),
    ("source_name", pa.string()),
    ("raw_id", pa.string()),
    ("procedure_id", pa.string()),
    ("garment_group", pa.string()),
    ("subject_group", pa.string()),
    ("scene_group", pa.string()),
    ("backend", pa.string()),              # human_rgbd | softgym | grid | physical_arm | ditto_rigid
    ("action_space", pa.string()),         # bimanual_ee_14d | human_bimanual_14d | ee_delta_7d | joint_14d | none
    ("n_frames", pa.int32()),
    ("n_actions", pa.int32()),
    ("fps", pa.float32()),
    ("has_rgb", pa.bool_()),
    ("has_depth", pa.bool_()),
    ("has_calibration", pa.bool_()),
    ("qc_passed", pa.bool_()),
    ("bundle_key", pa.string()),           # relative key to curated/.../bundle.json
    ("bundle_sha256", pa.string()),
])

RELEASE_MEMBER_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("episode_id", pa.string()),
    ("procedure_id", pa.string()),
    ("study_role", pa.string()),           # dev | reference (sealed test never enters prod)
    ("split", pa.string()),                # train | val (80/10 dev pool; 10% test is sealed in eval-private)
    ("garment_group", pa.string()),
    ("bundle_key", pa.string()),
    ("bundle_sha256", pa.string()),
])

# ---------------------------------------------------------------------------
# Gold model feed schemas
# ---------------------------------------------------------------------------

# M1 (ACT) + M2 (Diffusion) share the exact same policy_pairs feed.
POLICY_PAIRS_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("pair_id", pa.string()),
    ("split", pa.string()),                # train | val (80/10 dev pool; trainers may randomly resample by garment_group)
    ("procedure_id", pa.string()),
    ("demo_episode_id", pa.string()),
    ("demo_bundle_key", pa.string()),      # provides demo_rgb [11, 224, 224, 3]
    ("exec_episode_id", pa.string()),
    ("exec_bundle_key", pa.string()),      # provides dense obs [N+1,...], actions [N,7]
    ("n_exec_actions", pa.int32()),
    ("chunk_size", pa.int32()),            # 16
    ("action_dim", pa.int32()),            # 14 (bimanual L+R) or 7
    ("reviewed_by", pa.string()),
])

# M3 (Video -> DSL -> Skills)
VISUAL_PROGRAMS_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("program_id", pa.string()),
    ("split", pa.string()),                # train | val
    ("episode_id", pa.string()),
    ("bundle_key", pa.string()),
    ("frame_start", pa.int32()),
    ("frame_stop", pa.int32()),
    ("dsl_program", pa.string()),          # ordered DSL string
    ("landmarks_json", pa.string()),
    ("review_status", pa.string()),        # approved | pending
    ("annotator_code", pa.string()),
])

# M3 Skill Steps (first-class skill-level segments: grasp | fold | smooth | release)
SKILL_STEPS_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("skill_step_id", pa.string()),
    ("program_id", pa.string()),           # FK -> visual_programs.program_id
    ("episode_id", pa.string()),           # FK -> episode.episode_id
    ("split", pa.string()),                # train | val
    ("step_index", pa.int32()),            # 0, 1, 2, ...
    ("skill_name", pa.string()),           # grasp | fold | smooth | release
    ("target_landmark", pa.string()),      # LANDMARK_NAMES | fold_line_* | garment
    ("hand", pa.string()),                 # L | R | LR | none
    ("frame_start", pa.int32()),
    ("frame_stop", pa.int32()),
    ("precondition_met", pa.bool_()),
    ("postcondition_met", pa.bool_()),
    ("skill_outcome", pa.string()),        # success | occluded | slip | unreachable
])

# M4 (World Model + MPC)
DYNAMICS_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("sequence_id", pa.string()),
    ("split", pa.string()),                # train | val
    ("episode_id", pa.string()),
    ("bundle_key", pa.string()),           # state [N+1, L, 3], validity [N+1, L], actions [N, 7]
    ("backend", pa.string()),
    ("n_transitions", pa.int32()),         # N (states must have N+1)
    ("n_landmarks", pa.int32()),
    ("action_dim", pa.int32()),            # 14 (bimanual) or 7
    ("outcome_tag", pa.string()),          # success | slip | no_contact | recovery
])

# DITTO Reference (no policy training)
DITTO_REFERENCE_SCHEMA = pa.schema([
    ("release_id", pa.string()),
    ("episode_id", pa.string()),
    ("bundle_key", pa.string()),
    ("n_frames", pa.int32()),
    ("has_depth", pa.bool_()),
    ("has_calibration", pa.bool_()),
    ("protocol_tag", pa.string()),         # rigid_table_ii | garment_dev
])
