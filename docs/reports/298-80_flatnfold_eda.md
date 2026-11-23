# 298-80 — Flat'n'Fold source-index pilot and EDA

Historical v0.1 snapshot. For the current T-shirt-only subset, use
[`298-80_flatnfold_tshirt_eda.md`](298-80_flatnfold_tshirt_eda.md).

Release index: `data/manifests/298-80_flatnfold_source_v0.1.json` (`0.1-source-index`).
**Status: partial.** This is an indexed local-source pilot, not a validated
train/validation/test release of processed ZUPA `Episode` records.

## Source and method

- Source: [University of Glasgow record](https://researchdata.gla.ac.uk/1881/),
  Zhuang et al. (2025), DOI 10.5525/gla.researchdata.1881, CC BY 4.0.
- Scope: only the locally downloaded human T-shirt and robot napkin/sweater ZIPs.
  The grasp-point benchmark ZIP is separate and excluded from session counts.
- Counts below come from ZIP member names; one primary-camera RGB and one depth
  PNG per session were decompressed and CRC-checked. Other frames were not decoded.
- Splits group all sessions of the same filename-derived garment key together,
  stratified by garment category. This *source-data* test split is not the
  project's frozen unseen-procedure test set in `configs/splits.yaml`;
  that file was not changed.
- The original v0.1 manifest is retained as a historical snapshot; the current
  `scripts/build_298_80_release.py` builds the v0.2 T-shirt-only index instead.
- Raw ZIPs remain local and ignored by Git. The manifest contains paths and
  ZIP-index fingerprints, **not** full-archive SHA-256 hashes.

## Observed inventory

- Archives indexed: 11; compressed bytes: 366,555,308,874.
- Sessions: 346 (human 148; robot 198).
- Named garment groups: 20.
- Primary RGB frames: 92,544; depth frames: 92,576; exact timestamp pairs: 92,544.
- Unpaired primary-camera timestamps: RGB-only 0, depth-only 32.
- Sessions with the expected action CSV: 346/346.
- Sessions with a failed/missing sampled RGB-D read: 0/346.

| Source kind | Sessions | RGB frames | Depth frames | Exact pairs | RGB-only | Depth-only |
|---|---:|---:|---:|---:|---:|---:|
| human | 148 | 44,928 | 44,930 | 44,928 | 0 | 2 |
| robot | 198 | 47,616 | 47,646 | 47,616 | 0 | 30 |

Primary RGB frames per session: min 98; median 250; max 1000.

| Garment category | Sessions |
|---|---:|
| napkin | 139 |
| sstshirt | 148 |
| sweater | 59 |

| Development source split | Garments | Sessions |
|---|---:|---:|
| train | 12 | 228 |
| val | 4 | 57 |
| test | 4 | 61 |

Primary RGB timestamp span per session (capture span, **not**
validated episode duration): min 7.0 s; median 38.5 s; max 140.9 s across 346 sessions.

## Quality findings and decisions

- Exact timestamp pairing and sampled PNG reads are preliminary checks only;
  frame contents, full ZIP integrity, and action/RGB-D synchronization
  still need validation.
- No cloth-mask or frozen 12-landmark annotations were found in these archives;
  mask-area and visibility plots cannot be reported from this source as ground truth.
- Procedure IDs and paired demo/rollout `Episode` records are not established;
  therefore procedure balance, action-magnitude plots, and a usable model-training
  release are **not yet available**. Do not use the source splits as if they were
  the official development-procedure release.
- Next release step: coordinate source-to-`Episode` ingest and procedure mapping
  with the data-pipeline owner, validate every included record, then version a
  processed manifest with complete checksums and split/leakage tests.
