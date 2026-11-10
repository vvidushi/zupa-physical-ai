# 298-80 — Flat'n'Fold T-shirt source-index pilot and EDA

Release index: `data/manifests/298-80_flatnfold_tshirt_source_v0.2.json` (`0.2-source-index`).
**Status: partial.** This is an indexed local-source pilot, not a validated
train/validation/test release of processed ZUPA `Episode` records.

## Source and method

- Source: [University of Glasgow record](https://researchdata.gla.ac.uk/1881/),
  Zhuang et al. (2025), DOI 10.5525/gla.researchdata.1881, CC BY 4.0.
- Scope: only the locally downloaded human and robot T-shirt demonstration ZIPs
  (`sstshirt` and `lstshirt`). Shirt, napkin, sweater and other categories are
  excluded. The mixed-garment grasp-point ZIP is separate and excluded from
  demonstration counts and compressed bytes.
- Counts below come from ZIP member names; one primary-camera RGB and one depth
  PNG per session were decompressed and CRC-checked. Other frames were not decoded.
- Splits group all sessions of the same filename-derived garment key together,
  stratified by garment category. This *source-data* test split is not the
  project's frozen unseen-procedure test set in `configs/splits.yaml`;
  that file was not changed.
- Rebuild: `python3 scripts/build_298_80_release.py` from the repository root.
- Raw ZIPs remain local and ignored by Git. The manifest contains paths and
  ZIP-index fingerprints, **not** full-archive SHA-256 hashes.

## Observed inventory

- Archives indexed: 10; compressed ZIP bytes: 386,452,226,751 (359.9 GiB).
- Sessions: 282 (human 148; robot 134).
- Named garment groups: 10.
- Primary RGB frames: 97,115; depth frames: 97,135; exact timestamp pairs: 97,115.
- Unpaired primary-camera timestamps: RGB-only 0, depth-only 20.
- Sessions with the expected action CSV: 282/282.
- Sessions with a failed/missing sampled RGB-D read: 0/282.
- T-shirt groups in separate grasp-point ZIP: 10 (not demonstration sessions).

| Source kind | Sessions | RGB frames | Depth frames | Exact pairs | RGB-only | Depth-only |
|---|---:|---:|---:|---:|---:|---:|
| human | 148 | 44,928 | 44,930 | 44,928 | 0 | 2 |
| robot | 134 | 52,187 | 52,205 | 52,187 | 0 | 18 |

Primary RGB frames per session: min 98; median 334.5; max 1000.

| Garment category | Sessions |
|---|---:|
| lstshirt | 60 |
| sstshirt | 222 |

| Named garment group | Sessions |
|---|---:|
| lstshirt_black | 10 |
| lstshirt_brown | 10 |
| lstshirt_purple | 10 |
| lstshirt_white | 10 |
| lstshirt_whitehor | 20 |
| sstshirt_black | 37 |
| sstshirt_green | 60 |
| sstshirt_grey | 43 |
| sstshirt_greyad | 39 |
| sstshirt_whitenf | 43 |

| Development source split | Garments | Sessions |
|---|---:|---:|
| train | 6 | 153 |
| val | 2 | 80 |
| test | 2 | 49 |

Primary RGB timestamp span per session (capture span, **not**
validated episode duration): min 7.0 s; median 30.8 s; max 179.7 s across 282 sessions.

## Quality findings and decisions

- Exact timestamp pairing and sampled PNG reads are preliminary checks only;
  frame contents, full ZIP integrity, and action/RGB-D synchronization
  still need validation.
- No verified ground-truth cloth-mask or frozen 12-landmark annotations were
  identified in this index; mask-area and visibility plots cannot be reported
  from this source as ground truth.
- Procedure IDs and paired demo/rollout `Episode` records are not established;
  therefore procedure balance, action-magnitude plots, and a usable model-training
  release are **not yet available**. Do not use the source splits as if they were
  the official development-procedure release.
- Next release step: coordinate source-to-`Episode` ingest and procedure mapping
  with the data-pipeline owner, validate every included record, then version a
  processed manifest with complete checksums and split/leakage tests.
