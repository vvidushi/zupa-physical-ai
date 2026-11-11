# 298-80 — Flat'n'Fold T-shirt source-quality screen

Source index: `data/manifests/298-80_flatnfold_tshirt_source_v0.2.json` (`0.2-source-index`).
**Status: preliminary source QA, not a processed Episode release.**

- Indexed recording folders audited: 282.
- Action CSV rows parsed: 296,915.
- Sessions with no flagged findings: 152.
- Sessions with at least one screen finding: 130.
- Rows with missing or invalid pose values: 786.
- Repeated action timestamps (reported, not treated as failures): 28,301 rows across 134 sessions.

| Finding | Sessions |
|---|---:|
| bad_pose_rows | 130 |

## Scope and limits

- CSV values are screened for parseability, finite poses, gripper range and time order.
  Primary RGB timestamps are compared with action timestamp spans.
  Duplicate timestamps are reported separately from decreasing timestamps.
- The source index sampled one RGB and depth PNG per session; this audit does not
  decode every frame or compute full-archive SHA-256 checksums.
- A screen pass does not validate physical action semantics, camera calibration,
  cloth masks, 12-landmark ground truth, or human/robot coordinate transforms.
- ZUPA procedure IDs and reviewed demo/rollout pairings are unavailable. The source
  split must not be called a processed train/validation/test Episode release.

## Affected sessions

- `robot:sstshirt_black_1`: bad_pose_rows
- `robot:sstshirt_black_10`: bad_pose_rows
- `robot:sstshirt_black_2`: bad_pose_rows
- `robot:sstshirt_black_3`: bad_pose_rows
- `robot:sstshirt_black_4`: bad_pose_rows
- `robot:sstshirt_black_5`: bad_pose_rows
- `robot:sstshirt_black_6`: bad_pose_rows
- `robot:sstshirt_black_7`: bad_pose_rows
- `robot:sstshirt_black_8`: bad_pose_rows
- `robot:sstshirt_black_9`: bad_pose_rows
- `robot:sstshirt_green_1`: bad_pose_rows
- `robot:sstshirt_green_10`: bad_pose_rows
- `robot:sstshirt_green_11`: bad_pose_rows
- `robot:sstshirt_green_12`: bad_pose_rows
- `robot:sstshirt_green_13`: bad_pose_rows
- `robot:sstshirt_green_14`: bad_pose_rows
- `robot:sstshirt_green_15`: bad_pose_rows
- `robot:sstshirt_green_16`: bad_pose_rows
- `robot:sstshirt_green_17`: bad_pose_rows
- `robot:sstshirt_green_18`: bad_pose_rows
- `robot:sstshirt_green_19`: bad_pose_rows
- `robot:sstshirt_green_2`: bad_pose_rows
- `robot:sstshirt_green_20`: bad_pose_rows
- `robot:sstshirt_green_22`: bad_pose_rows
- `robot:sstshirt_green_23`: bad_pose_rows
- `robot:sstshirt_green_25`: bad_pose_rows
- `robot:sstshirt_green_26`: bad_pose_rows
- `robot:sstshirt_green_27`: bad_pose_rows
- `robot:sstshirt_green_28`: bad_pose_rows
- `robot:sstshirt_green_29`: bad_pose_rows
- `robot:sstshirt_green_3`: bad_pose_rows
- `robot:sstshirt_green_30`: bad_pose_rows
- `robot:sstshirt_green_4`: bad_pose_rows
- `robot:sstshirt_green_5`: bad_pose_rows
- `robot:sstshirt_green_6`: bad_pose_rows
- `robot:sstshirt_green_8`: bad_pose_rows
- `robot:sstshirt_green_9`: bad_pose_rows
- `robot:sstshirt_grey_1`: bad_pose_rows
- `robot:sstshirt_grey_10`: bad_pose_rows
- `robot:sstshirt_grey_2`: bad_pose_rows
- `robot:sstshirt_grey_3`: bad_pose_rows
- `robot:sstshirt_grey_4`: bad_pose_rows
- `robot:sstshirt_grey_5`: bad_pose_rows
- `robot:sstshirt_grey_6`: bad_pose_rows
- `robot:sstshirt_grey_7`: bad_pose_rows
- `robot:sstshirt_grey_8`: bad_pose_rows
- `robot:sstshirt_grey_9`: bad_pose_rows
- `robot:sstshirt_greyad_1`: bad_pose_rows
- `robot:sstshirt_greyad_10`: bad_pose_rows
- `robot:sstshirt_greyad_2`: bad_pose_rows
- `robot:sstshirt_greyad_3`: bad_pose_rows
- `robot:sstshirt_greyad_4`: bad_pose_rows
- `robot:sstshirt_greyad_5`: bad_pose_rows
- `robot:sstshirt_greyad_6`: bad_pose_rows
- `robot:sstshirt_greyad_7`: bad_pose_rows
- `robot:sstshirt_greyad_8`: bad_pose_rows
- `robot:sstshirt_greyad_9`: bad_pose_rows
- `robot:sstshirt_whitenf_1`: bad_pose_rows
- `robot:sstshirt_whitenf_10`: bad_pose_rows
- `robot:sstshirt_whitenf_11`: bad_pose_rows
- `robot:sstshirt_whitenf_12`: bad_pose_rows
- `robot:sstshirt_whitenf_13`: bad_pose_rows
- `robot:sstshirt_whitenf_14`: bad_pose_rows
- `robot:sstshirt_whitenf_15`: bad_pose_rows
- `robot:sstshirt_whitenf_2`: bad_pose_rows
- `robot:sstshirt_whitenf_3`: bad_pose_rows
- `robot:sstshirt_whitenf_4`: bad_pose_rows
- `robot:sstshirt_whitenf_5`: bad_pose_rows
- `robot:sstshirt_whitenf_6`: bad_pose_rows
- `robot:sstshirt_whitenf_7`: bad_pose_rows
- `robot:sstshirt_whitenf_8`: bad_pose_rows
- `robot:sstshirt_whitenf_9`: bad_pose_rows
- `robot:lstshirt_black_1`: bad_pose_rows
- `robot:lstshirt_black_10`: bad_pose_rows
- `robot:lstshirt_black_2`: bad_pose_rows
- `robot:lstshirt_black_3`: bad_pose_rows
- `robot:lstshirt_black_4`: bad_pose_rows
- `robot:lstshirt_black_5`: bad_pose_rows
- `robot:lstshirt_black_6`: bad_pose_rows
- `robot:lstshirt_black_7`: bad_pose_rows
- `robot:lstshirt_black_8`: bad_pose_rows
- `robot:lstshirt_brown_1`: bad_pose_rows
- `robot:lstshirt_brown_10`: bad_pose_rows
- `robot:lstshirt_brown_2`: bad_pose_rows
- `robot:lstshirt_brown_3`: bad_pose_rows
- `robot:lstshirt_brown_4`: bad_pose_rows
- `robot:lstshirt_brown_5`: bad_pose_rows
- `robot:lstshirt_brown_6`: bad_pose_rows
- `robot:lstshirt_brown_7`: bad_pose_rows
- `robot:lstshirt_brown_8`: bad_pose_rows
- `robot:lstshirt_brown_9`: bad_pose_rows
- `robot:lstshirt_purple_1`: bad_pose_rows
- `robot:lstshirt_purple_10`: bad_pose_rows
- `robot:lstshirt_purple_2`: bad_pose_rows
- `robot:lstshirt_purple_3`: bad_pose_rows
- `robot:lstshirt_purple_4`: bad_pose_rows
- `robot:lstshirt_purple_5`: bad_pose_rows
- `robot:lstshirt_purple_6`: bad_pose_rows
- `robot:lstshirt_purple_7`: bad_pose_rows
- `robot:lstshirt_purple_8`: bad_pose_rows
- `robot:lstshirt_purple_9`: bad_pose_rows
- `robot:lstshirt_white_1`: bad_pose_rows
- `robot:lstshirt_white_10`: bad_pose_rows
- `robot:lstshirt_white_2`: bad_pose_rows
- `robot:lstshirt_white_3`: bad_pose_rows
- `robot:lstshirt_white_4`: bad_pose_rows
- `robot:lstshirt_white_5`: bad_pose_rows
- `robot:lstshirt_white_7`: bad_pose_rows
- `robot:lstshirt_white_8`: bad_pose_rows
- `robot:lstshirt_white_9`: bad_pose_rows
- `robot:lstshirt_whitehor_1`: bad_pose_rows
- `robot:lstshirt_whitehor_10`: bad_pose_rows
- `robot:lstshirt_whitehor_11`: bad_pose_rows
- `robot:lstshirt_whitehor_12`: bad_pose_rows
- `robot:lstshirt_whitehor_13`: bad_pose_rows
- `robot:lstshirt_whitehor_14`: bad_pose_rows
- `robot:lstshirt_whitehor_15`: bad_pose_rows
- `robot:lstshirt_whitehor_16`: bad_pose_rows
- `robot:lstshirt_whitehor_17`: bad_pose_rows
- `robot:lstshirt_whitehor_18`: bad_pose_rows
- `robot:lstshirt_whitehor_19`: bad_pose_rows
- `robot:lstshirt_whitehor_2`: bad_pose_rows
- `robot:lstshirt_whitehor_20`: bad_pose_rows
- `robot:lstshirt_whitehor_3`: bad_pose_rows
- `robot:lstshirt_whitehor_4`: bad_pose_rows
- `robot:lstshirt_whitehor_5`: bad_pose_rows
- `robot:lstshirt_whitehor_6`: bad_pose_rows
- `robot:lstshirt_whitehor_7`: bad_pose_rows
- `robot:lstshirt_whitehor_8`: bad_pose_rows
- `robot:lstshirt_whitehor_9`: bad_pose_rows
