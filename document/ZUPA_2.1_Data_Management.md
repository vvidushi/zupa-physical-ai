# 2.1 Data Management Plan

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Liza Bharatkumar Lad (§2.1) · draft assembled by Zoheb Waghu · 7 October 2026

---

## 2.1.1 Data collection approaches

Data is acquired from one self-collected benchmark and three open datasets, and augmented with
simulated and teleoperated episodes. Every source enters the project through the same observation
schema (`Obs`/`Action`), so no model sees source-specific formats.

| Source | How collected | Role | Volume |
|---|---|---|---|
| **FoldDemo-60** | Self-recorded on a fixed rig; 10 procedures × 6 takes; **consent + IRB clearance required before recording** | Primary one-shot demonstrations; 7 dev / 3 held-out | 60 videos |
| **Flat'n'Fold** | Public download (Zhuang et al., 2024) | Perception pretraining — cloth masks + landmarks | 1,212 human + 887 robot demos |
| **VR-Folding** | Public download (HuggingFace) | One-shot demo inputs; DITTO trajectory extraction | ~80 GB |
| **BiFold** | Public download (Barbany et al., 2025) | Language-aligned folding → Model 3 DSL supervision | annotation set |
| **SoftGym episodes** | Scripted experts in simulation, dev procedures only | ~2,500 training episodes | generated |
| **SO-101 teleop** | LeRobot recording *(only if hardware lands)* | 4 skill primitives | contingent |

**Collection rules.** Each external file is recorded with its **source, SHA-256 checksum, licence,
and acquisition date** at download time. Dataset terms are verified per source before adoption. The
FoldDemo-60 recording follows fixed-rig guidelines (overhead camera, neutral background, consistent
geometry) and does not begin until consent/IRB clearance is in place.

## 2.1.2 Management methods

- **Schema conformance.** Every record is normalised to the shared `Obs`/`Action`/`Demo` dataclasses
  (`zupa/interfaces/schema.py`) — the ratified data contract. No model-specific preprocessing lives in
  a loader.
- **Cleaning and validation.** Corrupt or truncated items are dropped and *logged with a reason*
  (episodes in / dropped / why). Example checks already implemented in the Workbook-1 pipeline
  notebook: repair a Unicode-minus in a grasp-position cell then drop unparseable rows (Flat'n'Fold);
  keep a frame only if it is a non-empty JPEG (VR-Folding); drop an episode that is unreadable,
  non-finite, >50% duplicate rows, or shorter than 10 s (AgileX/SoftGym-style tables).
- **Provenance and immutability.** `data/raw/` is never edited; it is checksummed and treated as
  read-only. Derived data is regenerated from raw + a recorded preprocessing step.
- **Split integrity.** `configs/splits.yaml` is **frozen** after Phase 1 (7 dev / 3 held-out). The
  three held-out procedures are not looked at, debugged against, or plotted until 298B Phase 7.
- **Versioning.** Preprocessing is content-addressed: changing a cleaning step changes the cache key,
  so derived artifacts never silently drift from their inputs.

## 2.1.3 Storage methods

Directory layout (the only thing models read is `data/processed/`):

```
data/
  raw/        # never edited, checksummed, gitignored (flatnfold, vrfolding, bifold, folddemo60, softgym)
  interim/    # decoded frames, calibration
  processed/  # obs/*.zarr, demos/*.npz, episodes/*.zarr, dsl/*.jsonl  <- model input
  manifests/  # <source>.json: file list + sha256 + licence + date obtained   (committed)
```

- **Data is never committed** to the repository (public repo; licensed/consented material). The
  `.gitignore` excludes `data/raw/`, `data/interim/`, `data/processed/`, and checkpoints; only
  `data/manifests/` is tracked, as the record of what was obtained.
- **Capacity.** VR-Folding is ~80 GB; the full working set (raw + processed episodes + checkpoints) is
  budgeted at ~200 GB on the university cluster/NAS, with a 1 TB portable SSD as local backup (see
  §2.4). Checkpoints and run logs live under gitignored `checkpoints/` and `runs/`.

## 2.1.4 Usage mechanisms

- **Access through loaders only.** `zupa/interfaces/loaders.py` exposes `load_demo`,
  `load_episodes`, and `load_dsl_pairs`, each returning the shared schema types.
- **Zero-update enforced in code.** A loader asked for a held-out `procedure_id` in a `train`/`val`
  split raises `HeldOutLeakError` — the zero-update constraint is a mechanism, not a guideline. The
  single inference demonstration may condition perception, planning, and action, but never produces a
  gradient update for the test procedure.
- **Dev vs held-out.** Models train and ablate on dev procedures only; the held-out set is opened once,
  for the main comparison in 298B.
- **Licensing compliance.** Each dataset is used within its stated terms (recorded in the manifest);
  redistribution is avoided by committing manifests, not data.
- **Ethics.** FoldDemo-60 participants give informed consent; recordings are stored under the same
  provenance and access rules and are covered by the IRB determination.
