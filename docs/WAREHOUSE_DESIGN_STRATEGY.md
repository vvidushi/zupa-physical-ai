# ZUPA Warehouse Design Strategy (Raw → Clean → Production)

**Architecture:** Serverless Object-Storage Warehouse (**Azure Blob + Typed Parquet + PyArrow**, with optional **Azure Synapse Serverless SQL**). No DuckDB in ingestion, training, or serving.

---

## 1. Selected Datasets (3-Dataset Strategy for Multi-Category Variety)

| # | Dataset | Categories It Gives You | Why You Need It |
|---|---|---|---|
| **1** | **FoldDemo-60 (Core)** | Whatever you record (e.g., towel, napkin, T-shirt, shirt/sweater) | Gives multi-category human demo videos + M3 DSL labels across L0–L3. |
| **2** | **SoftGym (Core)** | Rectangular cloths (towels, napkins, cloths — multiple sizes/aspect ratios) | Gives dense `obs_t`, `14-D` bimanual (`L+R`) actions, and `N+1` states for M1, M2, M4. |
| **3** | **Flat'n'Fold (Required for category variety)** | 7 categories: `sstshirt`, `lstshirt`, `ssshirt`, `lsshirt`, `sweater`, `napkin30`, `napkin45` | Gives real RGB-D + grasp events across 7 distinct garment types for perception/landmark generalization & DITTO garment evaluation. |

> **Flat'n'Fold OneDrive Streaming Strategy:** On the shared OneDrive (`FNF_SHARE`), `Human_Demonstration/` (~167 GB) has 148 T-shirt takes, while the 7-category variety sits in `Robot_Demonstration/` (~700.7 GB across 7 ZIPs) and `Grasping_Point/grasp_point.zip` (~1.83 GB). Stream via HTTP byte-range requests (`docker_pipeline/pipeline/onedrive.py` + `remote_zip.py`) instead of downloading the full 870 GB locally at once.

### 1.1 Complete-Data Cleaning & Trainable-Only `prod/` Counts

The intended QC policy calls for quarantining takes with invalid data or steps beyond the action limits. **The current `prod-v1` builder does not implement that policy:** it clips Flat'n'Fold per-axis action deltas to 0.05 m and 0.15 rad, and excludes records whose parser returns None. Its absolute tracker states remain unclipped but are sampled to at most 257 states. The team must agree on a revised QC policy before changing a release. DITTO should use separately preserved full-rate fingertip tracks, not reconstruct the path from clipped action deltas. DITTO Rigid remains reference-only.

| Source | Complete Raw | Removed (Bad QC / Non-Trainable) | Clean Usable | **Prod Dev (`80% train + 10% val`)** | **Test Sealed (`10%`, undisclosed)** |
|---|---:|---:|---:|---:|---:|
| **Flat'n'Fold** (17 ZIPs / 869.58 GB, 7 categories) | ~1,400–2,000+ takes | ~10–15% bad/incomplete (~150–300) | **~1,250–1,700+** | **~1,125–1,530+** *(~1,000–1,360 train + ~125–170 val)* | **~125–170+** |
| **FoldDemo-60** (Campus RGB-D + M3 DSL) | 60 takes | ~3–5 bad QC takes | **~55–57** | **~49–51** *(~44–46 train + ~5–6 val)* | **~5–6** |
| **SoftGym** (`14-D` bimanual + `N+1` states) | 1,000–2,000+ rollouts | ~2–5% invalid/bounds | **~950–1,950+** | **~855–1,755+** *(~760–1,560 train + ~95–195 val)* | **~95–195+** |
| **DITTO Rigid** | 47 episodes | **47 excluded from training** *(rigid, no folding)* | 0 trainable *(47 ref only)* | **0 in train/val** | **0** |
| **Total Trainable** | **~2,460–4,060+ takes** | **~200–400** | **~2,255–3,705+** | **~2,030–3,335+** *(80% train + 10% val)* | **~225–370+** *(10% sealed)* |

### 1.2 80% Train / 10% Val / 10% Sealed Test Split Policy

* **Group-level split (`garment_group`):** All clean trainable episodes are partitioned by `garment_group` (never by individual episode) so the same garment never appears in two splits.
* **90% Dev Pool in `prod/` (`80% train` + `10% val`):** Published to `prod/<release_id>/train/` and `val/`. Because both splits are dev-visible, trainers may load the combined 90% `prod/` pool and **randomly re-sample `80% train / 10% val` per training run** (by `garment_group`, with the seed logged in run provenance and `manifest.json` `split_policy`).
* **10% Sealed Test (`eval-private/`):** Routed at ingest directly to `evaluation/raw-sealed/` and `evaluation/test_sealed/`. **Zero disclosure anywhere in `stage/curated/` or `prod/`** — no rows in `raw_asset`, `episode`, `release_member`, `manifest.json`, or `READY.json`.

---

## 2. Raw Stage: Existing CSVs as Individual Tables & Expected Columns

Every existing CSV in the raw/interim/manifest stage is modeled as its own source table before normalization:

| # | Raw / Source CSV Table | Expected Columns |
|---|---|---|
| **1** | `raw_manifest.csv` & `interim_manifest.csv` | `source`, `file`, `bytes`, `sha256`, `licence`, `url`, `date_obtained` |
| **2** | `flatnfold_tracker.csv` | `time`, `left_pos`, `left_ori`, `left_gripper`, `right_pos`, `right_ori`, `right_gripper` |
| **3** | `human_combined_all_gripper_changes.csv` & `robot_combined_all_gripper_changes.csv` | `name`, `subname`, `index`, `time`, `pc_time`, `original_pos_left`, `original_ori_left`, `original_pos_right`, `original_ori_right`, `grasp_pos_left`, `grasp_pos_right`, `left_gripper`, `right_gripper` |
| **4** | `human_grasp_events.csv` & `robot_grasp_events.csv` | `demo_id`, `operator`, `garment`, `category`, `event_index`, `time_ns`, `left_gripper`, `right_gripper`, `pos_left_x`, `pos_left_y`, `pos_left_z`, `pos_right_x`, `pos_right_y`, `pos_right_z` |
| **5** | `extract_log.csv`, `download_exclusions.csv`, `dropped_episodes.csv` | `episode_id`, `source`, `stage`, `reason`, `detail`, `error`, `src_frames`, `src_rows`, `src_fps`, `n_frames`, `fps`, `instance`, `sequence`, `n_events`, `unicode_minus_cells_repaired`, `unparseable_cells` |
| **6** | `processed_episodes.csv` & `pipeline_counts.csv` | `episode_id`, `source`, `category`, `procedure`, `n_steps`, `fps`, `duration_s`, `dup_frame_frac`, `len_gap_frames`, `fields`, `partial_pointcloud_frac`, `unit`, `n_in`, `n_dropped`, `n_out` |

---

## 3. Raw → Clean → Final Production Tables

### Storage Zones (Azure Blob Containers)
1. **Bronze (`raw-private/`):** Immutable raw assets + exact byte `raw_sha256` (never a locator hash). Sealed L3 takes route directly to `eval-private/`.
2. **Staging & QC (`team-dev/staging/`):** Decode, align clocks, verify finite values, `14-D` bimanual (`L+R`) action bounds (`±0.05 m`, `±0.15 rad` per arm), and `len(states) == len(actions) + 1`. Record `accepted`, `quarantined`, `deferred`, or `unchanged`.
3. **Curated Silver (`team-dev/curated/`):** Immutable per-episode `payload.npz` + `bundle.json` (shapes, dtypes, SHA-256, coordinate frame, `measured`/`proxy` provenance).
4. **Gold Release (`team-dev/releases/<release_id>/`):** Typed Parquet feeds + `manifest.json` + `READY.json` (written **last** after all integrity checks pass).
5. **Sealed Eval & Results (`eval-private/` & `results-private/`):** Isolated held-out demos, evaluation cases, trial traces, and blinded ratings.

### Final Production Tables & Columns

#### A. Lineage, QC & Silver Catalog
* **`source_version`**: `source_id (PK)`, `source_name`, `revision`, `license`, `upstream_uri`, `acquired_at`
* **`raw_asset`**: `raw_id (PK)`, `source_id (FK)`, `take_id`, `member_path`, `bytes`, `raw_sha256`, `is_sealed`
* **`ingest_event`**: `event_id (PK)`, `raw_id (FK)`, `idempotency_key`, `job_id`, `batch_id`, `transform_version`, `status`, `reason`, `bytes_processed`, `timestamp_utc`
* **`quality_check`**: `check_id (PK)`, `event_id (FK)`, `check_name`, `passed`, `expected_count`, `observed_count`, `repaired_count`, `dropped_count`
* **`calibration`**: `calibration_id (PK)`, `workcell_id`, `rev`, `intrinsics_3x3`, `extrinsics_4x4`, `validated_at`
* **`episode`**: `episode_id (PK)`, `raw_id (FK)`, `calibration_id (FK)`, `source_name`, `procedure_id`, `garment_group`, `subject_group`, `scene_group`, `backend`, `action_space`, `n_frames`, `n_actions`, `fps`, `has_rgb`, `has_depth`, `has_calibration`, `qc_passed`, `bundle_key`, `bundle_sha256`

#### B. Release Governance & Gold Model Feeds (`releases/dev-v1/`)
* **`release`**: `release_id (PK)`, `split_protocol_sha256`, `manifest_sha256`, `ready_at`
* **`procedure_role`**: `release_id (PK, FK)`, `procedure_id (PK)`, `study_role (dev|held_out|reference)`
* **`release_member`**: `release_id (PK, FK)`, `episode_id (PK, FK)`, `procedure_id`, `study_role`, `split (train|val)`, `garment_group`, `bundle_key`, `bundle_sha256`
* **`policy_pairs`** *(M1 ACT + M2 Diffusion)*: `pair_id (PK)`, `release_id (FK)`, `split`, `procedure_id`, `demo_episode_id (FK)`, `demo_bundle_key`, `exec_episode_id (FK)`, `exec_bundle_key`, `n_exec_actions`, `chunk_size (16)`, `action_dim (14 bimanual L+R, or 7)`, `reviewed_by`
* **`visual_programs`** *(M3 Video → DSL → Skills)*: `program_id (PK)`, `release_id (FK)`, `episode_id (FK)`, `split`, `bundle_key`, `frame_start`, `frame_stop`, `dsl_program`, `landmarks_json`, `review_status`, `annotator_code`
* **`skill_steps`** *(M3 Skill Primitives)*: `skill_step_id (PK)`, `release_id (FK)`, `program_id (FK)`, `episode_id (FK)`, `split`, `step_index`, `skill_name (grasp|fold|smooth|release)`, `target_landmark`, `hand (L|R|LR|none)`, `frame_start`, `frame_stop`, `precondition_met`, `postcondition_met`, `skill_outcome`
* **`dynamics`** *(M4 World Model + MPC)*: `sequence_id (PK)`, `release_id (FK)`, `episode_id (FK)`, `split`, `bundle_key`, `backend`, `n_transitions (N)`, `n_landmarks`, `action_dim (14 bimanual L+R, or 7)`, `outcome_tag` *(invariant: `len(states) == N + 1`)*
* **`ditto_reference`** *(DITTO Read-Only)*: `release_id (PK, FK)`, `episode_id (PK, FK)`, `bundle_key`, `n_frames`, `has_depth`, `has_calibration`, `protocol_tag`

#### C. Sealed Evaluation & Results (`eval-private/` & `results-private/`)
* **`case`**: `case_id (PK)`, `sealed_demo_id (FK)`, `procedure_id`, `level (L0..L3)`, `scene_seed`, `perturbation`, `private_target_ref`
* **`model_run`**: `run_id (PK)`, `release_id (FK)`, `method (ditto|m1|m2|m3|m4)`, `weights_sha256`, `config_sha256`, `train_seed`, `release_sha256`
* **`trial`**: `trial_id (PK)`, `run_id (FK)`, `case_id (FK)`, `terminal_outcome`, `milestones`, `interventions`, `trace_key`
* **`rating`**: `rating_id (PK)`, `trial_id (FK)`, `rater_code`, `adjudicated_success`, `failure_mode`, `scoring_version`

---

## 4. Architecture Diagrams

* **Raw CSVs → Production Parquet Tables:** `docs/figures/raw_csv_to_prod_tables.png`
* **Canonical Warehouse ER Diagram:** `docs/figures/warehouse_er_diagram.png`
* **5-Method Model Architecture:** `docs/figures/model_architecture_design.png`

---

## 5. Quickstart: OneDrive / Sim → Azure Production (`prod-v1`)

```bash
# 1. Configure Azure Blob credentials
pip install -r scripts/warehouse_design/azure_warehouse/requirements.txt
cp scripts/warehouse_design/azure_warehouse/.env.example scripts/warehouse_design/azure_warehouse/.env

# 2. Stream Flat'n'Fold + generate FoldDemo-60 & 2-hand SoftGym -> assemble prod-v1 -> publish & verify
PYTHONPATH=scripts python scripts/warehouse_design/azure_warehouse/build_prod_from_raw.py \
  --stage all --out-root /tmp/zupa_prod_rgbd16 --release prod-v1 --softgym-episodes 1000 --rgb-frames 16 --verify

# 3. Stage prod-v1 locally for training / evaluation and load via interfaces.loaders
PYTHONPATH=scripts python scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py \
  stage-local --release prod-v1 --dest data/warehouse
```

In Python, all models and the baseline read from the staged release through `scripts/interfaces/loaders.py`:
- `load_demo(procedure_id, take=0)` → `Demo` (`11` RGB-D `Obs` keyframes, `14-D` `states`/`actions`, `fps`, `landmarks`)

### Human hand tracks and landmarks

Existing `prod-v1` human states are back-of-hand tracker poses, sampled to at most 257 points; they are not fingertip positions. The release does not contain full-rate fingertip tracks. `load_demo()` only fills `Demo.hands` when episode sidecars containing real fingertip tracks are available; it never labels tracker poses or simulator displacements as fingertips.

Prepare a separate annotation directory from the dev release catalog and Sujith's landmarks (unusable and unmatched takes are reported):

```bash
PYTHONPATH=scripts python -m warehouse_design.prepare_demo_annotations \
  --release data/warehouse/releases/prod-v1 --output data/warehouse-annotations \
  --landmarks /path/to/landmarks.json
```

To also prepare full-rate tracks, supply `--raw-dir /path/to/human_sstshirt --grasp-csv /path/to/combined_all_gripper_changes.csv`. The raw directory must contain `<take>/bag/tracker_total_zed_modified.csv`. The converter uses the existing Flat'n'Fold tracker-local grasp offsets and preserves recorded timestamps and gripper samples. It only creates sidecars for train/val episode IDs, refuses to write inside the release, and does not overwrite sidecars. Obtain and validate the raw inputs before use.

Alternatively, stream the dev-only tracker CSVs and calibration directly from the project's OneDrive source:

```bash
PYTHONPATH=scripts python -m warehouse_design.fetch_demo_tracks \
  --release data/warehouse/releases/prod-v1 --output data/warehouse-annotations
```

The upstream `Grasping_Point/grasp_point.zip` includes point clouds for several short-sleeved shirt colors, but the release itself does not include those scans. Per-take flat-scan coverage still needs validation. Landmark sidecars describe the annotated scan and its visibility; the same landmarks are currently attached to each demo observation rather than tracked over time.

`human-hands-v1` has both tracks and landmarks for `ep_flatnfold_0035`, `ep_flatnfold_0037`, `ep_flatnfold_0038`, `ep_flatnfold_0039`, and `ep_flatnfold_0040`. Use the episode ID to select the same take in each trial:

```python
from interfaces.loaders import load_demo

demo = load_demo(
    "fold_tshirt_basic",
    episode_id="ep_flatnfold_0035",
    prod_dir="data/warehouse/releases/prod-v1",
    annotations_dir="data/warehouse-annotations",
)
```

The `z2_daily_sstshirt_black_2` annotation has a corresponding upstream `.pcd`, but the take has no matching `prod-v1` development catalog entry. `z2_daily_sstshirt_green_2` has tracks but its scan failed the flat-scan check. To expand coverage, use the upstream `combined_all_gripper_changes.csv` and its `pc_time` values to locate scan files, confirm the association with each development take, then check whether the scan represents the flat starting shirt before generating landmarks. The archive groups scans by shirt color, so color alone cannot identify a take.

`human-hands-v2` includes the same 134 hand tracks and 17 landmark files. The 12 added takes are `ep_flatnfold_0033`, `ep_flatnfold_0041`, `ep_flatnfold_0042`, `ep_flatnfold_0044`, `ep_flatnfold_0046`, `ep_flatnfold_0047`, `ep_flatnfold_0050`, `ep_flatnfold_0062`, `ep_flatnfold_0092`, `ep_flatnfold_0130`, `ep_flatnfold_0146`, and `ep_flatnfold_0147`. They passed the existing extractor's flat-scan, handedness, and geometry checks. Tracker timestamps, rotations, and gripper samples matched the corresponding hand sidecars. These landmarks are automatic estimates and have yet to be evaluated in DITTO.

To use the expanded set, stage it beside the existing annotations and pass the new directory to `load_demo`:

```bash
PYTHONPATH=scripts python -m warehouse_design.annotation_release stage \
  --release data/warehouse/releases/prod-v1 \
  --annotations data/warehouse-annotations-v3 --version human-hands-v3
```

`human-hands-v3` preserves the original samples and adds hand-specific QC. Each `hands/<episode_id>.npz` contains `hand_qc_passed`, `jump_limit_m`, and each hand's `*_max_jump_m` and `*_jump_indices`. An index is the destination of an adjacent fingertip displacement greater than 0.25 m. This flag is separate from the base release's `qc_passed`. Inspect it before selecting demos. Of the 17 annotated demos, seven pass this check: `ep_flatnfold_0033`, `ep_flatnfold_0041`, `ep_flatnfold_0046`, `ep_flatnfold_0047`, `ep_flatnfold_0062`, `ep_flatnfold_0146`, and `ep_flatnfold_0147`.

For debugging, a policy may repair a copy of a flagged track. A flagged transition alone does not identify which endpoint is wrong. Recheck the resulting track and preserve timestamps and gripper events. For shared evaluation, agree on one preprocessing rule for all methods before using repaired tracks.

Pass `annotations_dir="data/warehouse-annotations"` to `load_demo`. By default (`frame="raw"`), hand and landmark coordinates, and the release's Flat'n'Fold `states` and `actions`, remain in the Flat'n'Fold raw tracker frame (approximately y-up, table near y = -1.27 m), not simulator z-up. Rotation is axis-angle in the raw frame.

To get the simulator frame, pass `frame="sim"`. It is opt-in, so models already trained on the raw release are unaffected. It applies one fixed transform to every Flat'n'Fold episode (`scripts/interfaces/frames.py`): `p_sim = 0.71 * R (p_raw - (0.09, -1.266, -0.84)) + (-0.01, 0.06, 0)`, where `R` maps (x, y, z) to (x, -z, y), so tracker up (+y) becomes simulator up (+z) and the table lands at z = 0. The origins are the mean flat-shirt centre in the 17 landmark takes of `human-hands-v3` and the centre of the simulator's standard T-shirt. The 0.71 scale is the square root of the shirt-area ratio, simulator standard T-shirt over the mean human shirt. Positions, rotations, action deltas, hands and landmarks are converted together. Scale applies to positions and position deltas only; orientations become `R O` and world-frame rotation deltas `R dR R^T`. Grippers, timestamps and images are unchanged. SoftGym demos are already in the simulator frame and are returned unchanged; other sources raise. The transform does not fit any particular test scene: each take's shirt pose and size still vary (measured landmark centres within about 8 cm of the simulator shirt, and some takes lie rotated about 90 degrees on the table), and matching them is left to each model.

Time is seconds from the first tracker sample. Offset-derived fingertips are estimates. Frame timestamps are estimated uniformly over the track duration; original RGB-D timestamps are not stored and exact synchronization is not guaranteed. Simulator and other sources are not assumed to have valid fingertip sidecars.

For staging, install `pip install -e '.[warehouse]'`, copy `scripts/warehouse_design/azure_warehouse/.env.example` to `.env`, and configure Entra ID (`az login`) with blob read/list access to `team-dev`, or a suitably scoped read/list SAS. Never share an account key or commit credentials. `stage-local` downloads both the release prefix and `curated/`, then checks the manifest hash; it does not download `eval-private`.

Annotations are a separate versioned package, bound to the release's manifest and development catalog. Package and inspect the upload plan locally:

```bash
PYTHONPATH=scripts python -m warehouse_design.annotation_release package \
  --release data/warehouse/releases/prod-v1 --annotations data/warehouse-annotations --version human-hands-v1
PYTHONPATH=scripts python -m warehouse_design.annotation_release publish \
  --release data/warehouse/releases/prod-v1 --annotations data/warehouse-annotations --dry-run
```

When publication is authorized, omit `--dry-run`. The publisher refuses an existing version, verifies uploaded checksums, and writes `READY.json` last. A failed partial upload requires a new version or an administrator's cleanup; do not overwrite it. A teammate with read/list access stages the release and then explicitly stages the annotations:

```bash
PYTHONPATH=scripts python -m warehouse_design.annotation_release stage \
  --release data/warehouse/releases/prod-v1 --annotations data/warehouse-annotations --version human-hands-v1
```

Staging verifies the manifest, each file, and the matching release. `load_demo` also verifies a packaged annotation directory. The package is stored under `team-dev/annotations/prod-v1/human-hands-v1/`; it does not modify the existing release or access the sealed container.
- `load_warehouse_dev_splits(prod_dir, seed=...)` → `80% train / 10% val` grouped by `garment_group`
- `load_dsl_pairs(split, prod_dir=...)` → Model 3 `(bundle_key, dsl_program)` pairs
