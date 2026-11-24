# ZUPA Prod Warehouse Data Breakdown (`prod-v1`)

- **Azure Storage Account**: `zupawarehouse01` (`team-dev` + `eval-private`, Prod-only)
- **Google Drive Mirror (Flat'n'Fold)**: `gdrive_zupa:flatnfold cloud warehouse/` (`prod_dev/` + `test_sealed/flatnfold/`)
- **Per-Episode Modality**: Full-length `14-D` bimanual `(N+1 states, N actions)` + `16 × 224×224` RGB (`uint8`) + `16 × 224×224` Depth (`uint16` mm)

---

## Table 1: Raw Size vs. Prod Size & Reason for Size Difference

| Dataset | Raw Size (Original) | Prod Size (`Train + Val + Sealed Test`) | Episode Loss % | Byte Size Reduction | Reason for Loss / Size Difference |
|---|---:|---:|---:|---:|---|
| **Flat'n'Fold** *(7 Robot + 8 Human ZIPs)* | **`809.86 GiB`** (`869.58 GB`) | **`1,519.65 MiB`** (`1.48 GiB`) | **`0%`** (`643 / 643` eps kept) | **`99.82%`** (`~546×` smaller) | Zero episodes lost. Trimmed redundant `.mp4`/`.db3` ROS bags, side cameras, and `.pcd` point clouds (`1.79 GiB`); downsampled `1280×720` → `224×224` and `~600` frames → `16` RGB + `16` Depth keyframes + full `14-D` trajectories. |
| **FoldDemo-60** *(Campus RGB-D + M3 DSL)* | **`~2–5 GiB`** | **`3.31 MiB`** | **`0%`** (`60 / 60` eps kept) | **`~99.9%`** | Zero episodes lost. Stored as `16` compressed `224×224` RGB+Depth keyframes + M3 DSL visual programs & skill steps instead of raw full-res video. |
| **SoftGym** *(`14-D` bimanual sim)* | **`~1–2 GiB`** *(on-the-fly sim)* | **`55.63 MiB`** | **`0%`** (`1,000 / 1,000` eps kept) | **`~95–97%`** | Zero episodes lost. Simulator frames (`224×224` RGB+Depth) + `14-D` `(N+1 states, N actions)` compress tightly with `savez_compressed`. |
| **DITTO Rigid** *(Reference only)* | **`~3–5 GiB`** | **`2.0 KiB`** (`ditto_reference.parquet`) | **`100%` excluded from training** (`47 / 47` ref only) | **`99.99%`** | Rigid-body baseline (no cloth folding); excluded from `train/val/test` and kept strictly as `is_trainable=False` reference metadata. |
| **Total (incl. Gold Parquets)** | **`~875–880 GB`** | **`1,578.85 MiB`** (`1.54 GiB`) | **`0%` trainable loss** | **`~99.82%`** | All `1,703` trainable episodes + `47` reference preserved; only redundant raw media/resolution trimmed. |

---

## Table 2: Dataset Paths, Split Percentages & Episode Counts (`prod-v1`)

| Dataset | Train Path (`team-dev`) | Val Path (`team-dev`) | Sealed Test Path (`eval-private`) | Split % (`Train / Val / Sealed`) | Breakdown Count (`Train / Val / Sealed / Total`) |
|---|---|---|---|---|---|
| **Flat'n'Fold** | `releases/prod-v1/bundles/flatnfold/` + `releases/prod-v1/train/` | `releases/prod-v1/bundles/flatnfold/` + `releases/prod-v1/val/` | `test_sealed/flatnfold/` | **`80.6% / 9.6% / 9.8%`** | **`518` / `62` / `63` / `643`** *(495 Robot + 148 Human)* |
| **FoldDemo-60** | `releases/prod-v1/bundles/folddemo60/` + `releases/prod-v1/train/{visual_programs,skill_steps}/` | `releases/prod-v1/bundles/folddemo60/` + `releases/prod-v1/val/{visual_programs,skill_steps}/` | `test_sealed/folddemo60/` | **`83.3% / 8.3% / 8.3%`** | **`50` / `5` / `5` / `60`** |
| **SoftGym (`14-D`)** | `releases/prod-v1/bundles/softgym/` + `releases/prod-v1/train/{policy_pairs,dynamics}/` | `releases/prod-v1/bundles/softgym/` + `releases/prod-v1/val/{policy_pairs,dynamics}/` | `test_sealed/softgym/` | **`75.0% / 13.0% / 12.0%`** | **`750` / `130` / `120` / `1,000`** |
| **DITTO Rigid** | `releases/prod-v1/reference/ditto_reference.parquet` *(ref only)* | — | — | **`0% / 0% / 0%`** *(100% ref)* | **`0` / `0` / `0` / `47` ref** |
| **Total Trainable** | `team-dev/releases/prod-v1/` (`90%` Dev Pool) | `team-dev/releases/prod-v1/` *(random 10% val resample)* | `eval-private/test_sealed/` (`10%` Sealed) | **`77.4% / 11.6% / 11.0%`** *(grouped by `garment_group`)* | **`1,318` / `197` / `188` / `1,703` trainable** *(+ `47` ref)* |

---

## Split & Resampling Policy
- **90% Dev Pool (`team-dev/releases/prod-v1/`)**: `Train` (`1,318` eps) + `Val` (`197` eps) = `1,515` episodes (`1,422.95 MiB`). At training time, `load_warehouse_dev_splits(..., resample_seed=...)` in `scripts/interfaces/loaders.py` randomly re-samples `80% train / 10% val` by `garment_group` so validation can be refreshed after loss/hyperparameter tuning.
- **10% Sealed Test (`eval-private/test_sealed/`)**: `188` episodes (`155.90 MiB`), never disclosed in `team-dev` or `manifest.json`, reserved strictly for inference-level robot evaluation.
