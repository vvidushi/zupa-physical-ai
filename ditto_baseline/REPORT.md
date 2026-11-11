# DITTO baseline: honest status report

ZUPA, SJSU DATA 298A, Team 4. Owner: Sujith Dugyala. Linear: 298-66 (part A), 298-81 (part B), 298-82 (this report).
Date: 2026-11-10. Nothing in this report has been reviewed by the team yet.

## 1. Summary

| Part | Question | Status | One-line answer |
|---|---|---|---|
| A. Table II reproduction (298-66) | Does the authors' DITTO code give the paper's numbers? | **Partial** | Medians match Table II; means are about 2x the paper's. Cause unknown. |
| B. Real human demos (Flat'n'Fold, 298-81 with some changes) | Given one real human t-shirt fold, does DITTO place the moves correctly on a new shirt? | **Works, first results** | Placement is accurate (median 2.7 cm, 0.015 rad), but the fold rarely succeeds (7%), and the fold score is too sensitive to trust. |

What this means for ZUPA: in part B, DITTO **places** the demonstrated motion well but open-loop replay **does not reliably finish the fold** on cloth. That is the motivating result the baseline is meant to give ("does trajectory-level transfer survive a deformable object?"). It is a first result from a rough simulator and 6 demos, not a final number.

Two names are used on purpose:
- **DITTO**: the authors' pipeline (LoFTR/RAFT correspondences on RGB). Only part A runs it.
- **DITTO-adapted**: our version for cloth. It aligns the demo to the live scene from **garment landmarks** with RANSAC (yaw + translation) and replays the demonstrator's hand track open loop. Part B uses it. It is not a reproduction of the paper.

## 2. Part A: Table II reproduction on rigid objects (298-66)

Authors' code (upstream commit 46f9c71) and data, RTX 5080, WSL2 Ubuntu 22.04, 47 of 47 episodes, 0 crashes. Target: LoFTR without CNOS, 0.2226 rad / 0.0387 m.

| Run | Protocol | Mean rot. | Mean trans. | Median rot. | Median trans. |
|---|---|---|---|---|---|
| Paper | Table II | 0.2226 rad | 0.0387 m | n/a | n/a |
| Run 2 (primary) | Paper's per-timestep metric, `tennisball_cup` merged | 0.4685 | 0.0871 | 0.2496 | 0.0472 |
| Run 1 | Upstream's current default metric | 0.4282 | 0.0492 | 0.2079 | 0.0277 |

- Medians of all four paper methods fall inside our 95% bootstrap interval for 7 of 8 values (exception: LoFTR translation).
- Means are 1.9-2.4x the paper's for every method, driven by a heavy tail (about 13% of timesteps above 1 rad rotation error; 81 "Ransac Failed" lines in run 2).
- The paper does not say which statistic Table II uses, and the authors' notebook prints a mean. The median agreement was found after trying several aggregations, so it is a hypothesis, not a confirmation.
- The paper's method ranking is not reproduced (the methods overlap within their intervals).

**Not resolved:** why the means are about 2x. Next step: ask the authors (robot-learning-freiburg/DITTO) which statistic and code version produced Table II.

Details: `results/20261107T040647Z_paper_protocol/README.md`, `results/20261107T020153Z/README.md`.

## 3. Part B: real human demos from Flat'n'Fold (298-81, with some changes)

298-81 was planned as "run DITTO through the shared evaluation harness". It changed: the demonstrations are real human folds from Flat'n'Fold instead of the simulator's scripted fold, and the simulator has two grippers because the humans fold with both hands. The shared harness, simulator and `Action` schema are not changed.

Not part of the official five-way comparison: it uses **two grippers** (the other conditions use one) and a target built from the human's own moves.

### 3.1 Data

- Flat'n'Fold `human_sstshirt_135-148_2026-10-27.zip` (12.3 GB). The download stopped at about 6.5 GB, so only the first **7 complete takes** were extracted (black_2, green_1, green_2, grey_1, grey_2, greyad_1, greyad_2); the 8th (whitenf_1) is cut off.
- Each take: about 15-23 s, 210-330 frames of RGB + depth, left/right hand trackers with a 0/1 gripper signal.
- Flat'n'Fold `Grasping_Point` set: `combined_all_gripper_changes.csv` and masked point clouds of the shirt. **42 scans** match these 7 takes (one just before each annotated grasp).
- Both come from the same tracker recordings, so they are not independent of each other.

### 3.2 Pipeline (code in `flatnfold/`)

1. **Hand tracks** (`tracks.py`): per-frame tracker positions and grip.
2. **Fingertips** (`mapping.py`): the trackers sit on the back of the hand. Flat'n'Fold's own grasp points sit at a fixed offset in each tracker's frame (about 0.116 m, spread about 1 cm over 1206 grasps), so every tracker sample is moved to the pinch point.
3. **Shirt landmarks** (`landmarks.py`): from the scan of the flat shirt (just after the shake-out), fit the table plane with RANSAC (the masks also contain the person's arms and dark t-shirt), then find the 8 named points the simulator uses (collar, shoulders, sleeve cuffs, hem corners, centre). Sleeves folded under are marked not visible. Left and right are checked with the hand trackers (right hand on the right side in all 7 takes). **6 of 7 takes are usable**; green_2 has no flat scan.
4. **Mapping into the simulator** (`mapping.py`): the human shirt's body (hem corners + shoulders) is matched to the simulator shirt's body, with separate width and height scales (real shirts are bigger: width scale 0.58-0.77, height 0.72-0.82). After mapping, body landmarks agree within 2.9-5.0 cm on average; sleeve cuffs only within 8-13 cm (real sleeves angle down, simulated ones stick straight out).
5. **Two grippers** (`two_hand.py`): a subclass of the grid simulator with a left and a right pinch point. The shared simulator, `Action` schema and harness are unchanged.
6. **Replay and scoring** (`replay.py`): every human move after the shake-out is used, however many steps the human took (4-7 grasps per take here). The shake-out itself is skipped because the simulated shirt starts flat.
   - **Target**: the human's moves replayed on the test shirt with the **true** placement (similarity fit to the scene's ground-truth landmarks; evaluator side).
   - **DITTO-adapted**: the same moves with **its own** estimate (RANSAC yaw + translation from the human landmarks to the landmarks it sees; no scale, as in the paper).
   - **None**: the same moves with no alignment (lower bound).
   - Test scenes: the t-shirt at L0-L3, seeds 0-2, so 72 scenes. The human is mapped onto a separate reference scene (L0, seed 1000).

### 3.3 Results

**Main result: path error** (Table-II style: DITTO's transferred hand path vs the true one, over all fingertip samples):

| Level | DITTO rot. median (rad) | DITTO trans. median (m) | None rot. median | None trans. median |
|---|---|---|---|---|
| L0 (nominal pose) | 0.0201 | 0.0249 | 0.0104 | **0.0099** |
| L1 (moved + turned) | **0.0201** | **0.0249** | 0.2055 | 0.0643 |
| L2 (+ size, stiffness) | **0.0033** | **0.0274** | 0.2493 | 0.0786 |
| L3 (+ wrinkles) | **0.0146** | **0.0278** | 0.0967 | 0.0503 |
| All (72 scenes) | **0.0153** | **0.0268** | 0.0679 | 0.0393 |

- When the shirt is moved, turned or resized (L1-L3), DITTO-adapted is 2-3x closer than no alignment in translation and about 10x closer in rotation.
- At L0 no alignment is better (1.0 cm vs 2.5 cm): the test shirt is almost where the demo shirt was, and DITTO's estimate only adds the error of the human landmarks.
- The roughly 2.5 cm floor comes from the human landmarks (3-5 cm off after mapping), not from the scene: at L0 and L1 the error is identical for every seed of a take.
- Two alignment failures, both at L3 seed 1 (grey_1: 18.6 cm / 0.40 rad, greyad_2: 21.9 cm / 0.46 rad). That is why medians are reported; means are in `results/flatnfold/replay_summary.md`.
- **Not comparable with Table II.** The paper uses real RGB and full 6-DoF; here the live landmarks are perfect simulator values and the fit is planar.

**Secondary result: fold success in the simulator** (success = mask IoU >= 0.75 and every landmark within 3 cm of the target):

| | L0 | L1 | L2 | L3 | All |
|---|---|---|---|---|---|
| DITTO-adapted | 6% | 11% | 0% | 11% | **7% (5/72)** |
| None | 0% | 0% | 0% | 0% | 0% (0/72) |

**This score cannot be trusted on its own.** Replaying the *true* placement shifted by only 1-3 cm already fails, and not in order of the shift:

| True placement shifted by | L0 IoU (pass?) | L1 IoU (pass?) |
|---|---|---|
| 0 cm (same replay twice) | 1.00 (yes) | 1.00 (yes) |
| 1 cm | 0.73 (no) | 0.87 (no) |
| 2 cm | 0.92 (yes) | 0.76 (no) |
| 3 cm | 0.09 (no) | 0.15 (no) |

(take black_2). The folded stack is small (about 10 cm across) and 4-7 open-loop moves compound. Moving each grasp onto the nearest seen cloth point ("grasp snapping", similar in spirit to DITTO's grasp detector) was tried and did **not** reduce this sensitivity, so it is off.

### 3.4 What was tried and dropped

- A scripted 4-step t-shirt fold as the success target (`sim_fold4.py`, then a two-hand version in `two_hand.py`). Dropped because the number of steps must come from the human (takes have 4-7 grasps and differ in order), so the target is now built from the human's own moves. The two-hand scripted fold is still useful as a check: after fold 4 the shirt covers 6.9-7.0k px at L0/L1 with two grippers (ideal 6.9k) against 7.4-8.9k with one; neither is clean at every level (L2/L3: 5.9-8.2k with two, 5.8-9.4k with one).
- Labelling grasps as side-in / half / sideways (`segments.py`): kept for description only. Three takes fit side-in, side-in, half, sideways exactly; greyad_2 has no sideways fold; greyad_1 and grey_2 contain moves that slide the shirt.

## 4. Honest limitations

1. Grid simulator only; its own documentation says it is "good for pipeline tests; not for reported numbers". SoftGym has not been run, and Isaac Sim is out of scope for 298A.
2. Six human demos, one garment type (short-sleeve t-shirt), one dataset. FoldDemo-60 (the team's own recordings) is not available yet.
3. Live landmarks in the simulator are perfect; real perception would make DITTO's error larger.
4. The target and DITTO replay the same human moves, so part B measures **placement**, not whether the human's fold was good.
5. Part B uses two grippers and is not comparable with the one-gripper five-way comparison.
6. Fold success is unstable to 1-3 cm shifts (section 3.3).
7. Table II is only partially reproduced (means about 2x).
8. Team documents disagree on whether the DITTO paper reports task-success rates (README: none; two-semester plan: a 79% warping success over 150+ robot runs). Check the paper before the final report.

## 5. Open items

| Item | Owner / needs |
|---|---|
| Ask the DITTO authors which statistic and code version gave Table II | Sujith |
| Decide whether two grippers join the shared simulator and `Action` (part B is a working prototype; the architecture's V2 contract already plans two tools) | Team, Shreya |
| Run on SoftGym once it works; add a t-shirt there | Shreya, Sujith |
| More human demos: finish the Flat'n'Fold download, or FoldDemo-60 | Sujith, team |
| A fold score that is stable to small shifts (e.g. success over a small band of placements) | Sujith |
| Confirm the college robots (which arm, how many) | Team, professor |

## 6. Where everything is

Code and results (in this folder):

| Path | What |
|---|---|
| `REPORT.md` | this report |
| `README.md` | Table II setup and run instructions (part A) |
| `setup_linux.sh`, `download_data.sh`, `run_table_ii*.sh`, `evaluate_paper_protocol.py`, `analyze_*.py`, `summarize_results.py` | part A scripts |
| `results/20261107T020153Z/`, `results/20261107T040647Z_paper_protocol/` | part A results |
| `flatnfold/tracks.py` | part B: Flat'n'Fold hand tracks |
| `flatnfold/landmarks.py` | part B: shirt landmarks from the scans |
| `flatnfold/mapping.py` | part B: fingertip offset and human-to-simulator mapping |
| `flatnfold/two_hand.py` | part B: two-gripper simulator, runner, two-hand scripted fold |
| `flatnfold/segments.py` | part B: grasp labels (description only) |
| `flatnfold/sim_fold4.py` | part B: one-gripper scripted 4-step fold (dropped, kept for the record) |
| `flatnfold/replay.py` | part B: the experiment (target, DITTO-adapted, none) |
| `results/flatnfold/` | part B results: `replay_summary.md`, `replay_results.csv`, `replay_log.txt`, `landmarks.json`, `figures/` |

Part B also uses the RANSAC fit in `zupa/models/ditto/geometry.py`, which stays in the team layout (`zupa/models/<condition>/`).

Data (git-ignored, **not moved**: the DITTO, FlowControl and RAFT packages are installed in the `ditto-repro` environment straight from these folders):

| Path | Size | What |
|---|---|---|
| `data/raw/ditto_upstream/` | 54 GB | upstream DITTO code + extracted rigid-object data (part A) |
| `data/raw/demonstration_data.tar.gz` | 42 GB | DITTO dataset archive (part A) |
| `data/raw/ditto_flowcontrol/`, `data/raw/RAFT/` | 0.2 GB | DITTO dependencies (part A) |
| `data/raw/flatnfold/human_sstshirt/` | 6.2 GB | the 7 complete human t-shirt takes (part B) |
| `data/raw/flatnfold/grasp_clouds/` | 17 MB | the 42 matching shirt scans (part B) |
| `data/raw/flatnfold/grasp_point_csv/` | 3 MB | `combined_all_gripper_changes.csv` (part B) |
| `data/raw/flatnfold/grasping_point_outer/` | 1.8 GB | the Grasping_Point zip, still mostly zipped |
| `data/raw/flatnfold/human_sstshirt_meta/`, `video_black_2/` | 0.3 GB | early extracts (CSV only; one take's RGB); superseded by `human_sstshirt/` |
| `data/processed/flatnfold/` | 0.2 MB | per-take hand-track `.npz` from `tracks.py` |
| `runs/ditto/` | | part A raw run folders |

The original Flat'n'Fold zip is in the Windows Downloads folder.

## 7. How to rerun

From the repository root, in the `ditto-repro` environment:

```bash
# A. Table II (GPU, about 1 h 40 min)
bash ditto_baseline/run_table_ii_paper_protocol.sh

# B. Flat'n'Fold human demos (needs the extracted takes and scans above)
PYTHONPATH=. python ditto_baseline/flatnfold/tracks.py
PYTHONPATH=. python ditto_baseline/flatnfold/landmarks.py
PYTHONPATH=. python ditto_baseline/flatnfold/mapping.py
PYTHONPATH=. python ditto_baseline/flatnfold/replay.py        # about 30 min, 72 scenes
```
