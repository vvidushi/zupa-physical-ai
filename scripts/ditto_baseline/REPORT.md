# DITTO baseline report

ZUPA, SJSU DATA 298A, Team 4. Owner: Sujith Dugyala. Date: 2026-12-04.
Status: **draft for team review**. It covers the two-hand DITTO baseline on the shared evaluation harness, first with
simulator demos and then with real human demos from the team warehouse. The earlier phase (the Table II reproduction on
rigid objects and the one-hand Flat'n'Fold prototype, 2026-11-10) is kept unchanged in Appendix B.

Code state: `main` at 59c3c25, plus PR #38 (opt-in simulator frame for `load_demo`), plus the DITTO changes described
here (`scripts/ditto_baseline/policy.py`, `geometry.py`, `VERSIONS.md`, `tests/models/test_ditto.py`). Test suite:
163 passed, 2 skipped (both skipped tests need `torch`).

## Contents

1. Summary
2. What DITTO is and how we adapted it
3. How DITTO is tested
4. Data: the warehouse and the human demos
5. Results with simulator demos
6. Results with human demos: 0%
7. Why 0%: the problems in detail
8. Issues found along the way, and their status
9. Limitations
10. Decisions needed and next steps
11. Code, tests and settings
- Appendix A. How to reproduce
- Appendix B. Earlier phase (2026-11-10): Table II reproduction and one-hand prototype

---

## 1. Summary

### 1.1 The numbers

| Question | Answer |
|---|---|
| With a **simulator** demo, does DITTO fold the garment? | Often when the garment is only moved and turned: **71% at L0, 76% at L1**. Rarely once garments also change size, stiffness and wrinkles: **19% at L2, 29% at L3**. Overall **49%**, against **79%** for the scripted expert. |
| Why does it fail at L2/L3? | Mainly **garment size**. On the same L2 scenes, switching off only the size change raises DITTO from 19% to 43%. Switching off size, stiffness and wrinkles together raises it to 62%. |
| Does fitting the size help? (extra version `ditto_scale`) | The final shape gets closer to the target (mean IoU 0.834 to 0.890), but success barely moves (49% to 51%, within noise). |
| What happens under disturbances? | DITTO **28%**, scripted **39%**, measured after Shreya's PR #35 fixed two perturbation bugs we found. Neither recovers from a grasp slip or a push. |
| With **real human demos** (the 7 clean Flat'n'Fold takes)? | **0% (0 of 84 trials)** for the paper version. Both fitting extras also get 0 of 84 (`ditto_scale`, `ditto_affine`). The main reason is the test, not DITTO: for a human demo, the test's answer key is still the scripted robot's fold, not the fold the demo shows (section 7.4). |

### 1.2 Why human demos give 0%

ZUPA's goal is one-shot imitation: the model watches one demo and folds a new garment **the way the demo shows**. The
shared test decides success by comparing the final garment with an **answer key** (the target): the shape the scripted
robot produces when it folds the test garment with the procedure's script.

- With a **simulator demo**, the demo is the same scripted robot's fold, so the demo and the answer key show the same
  fold. The test is fair.
- With a **human demo**, the answer key is still the scripted robot's fold, but the demo shows the human's fold. For
  `fold_tshirt_basic`, the script folds the collar **down** onto the hem. All 7 humans fold the hem **up** onto the
  collar instead, and 5 of 7 then add a sideways fold. So the test marks a model wrong for doing what the demo shows:
  the human replays leave the folded shirt at the opposite end and score IoU 0.00–0.20, which is **worse than not
  moving at all (0.25)**.

**The main reason for the 0% is therefore the test, not DITTO: for human demos, the answer key does not match the
demo's fold.** Even a perfect copy of the human video would score 0%, and the same holds for every model given these
demos.

Three more problems sit on top of it, and they would still limit DITTO with a fair answer key:

1. Every take starts by lifting and shaking out the crumpled shirt, and replaying that crumpled the already-flat
   simulated shirt. **Fixed:** DITTO skips the shake-out.
2. The human shirts are wider and shorter than the simulated T-shirt, so the paper's move-and-turn fit leaves the
   landmarks a median 4.5–12.3 cm off, while the gripper only reaches 2 cm. An extra stretch fit brings this down to
   1.5–5.8 cm.
3. Only 25–67% of the replayed grasps catch cloth, against 100% with the simulator demo.

So with a fair answer key, DITTO would most likely still score low. (The earlier phase, which scored against the
human's own moves, reached 7%.) But that number would then measure DITTO, not a mismatched answer key.

### 1.3 Decisions needed from the team (details in section 10)

1. **Make the answer key for a human demo follow the demo's fold.** Recommended: label the fold steps each human take
   performs (sleeves in, hem up, sideways; section 7.4 already does this automatically), have the scripted robot perform
   those same steps on the test garment, and use its final shape as the answer key. The answer key stays a simulator
   result, which keeps Shreya's point that real cloth can't be compared directly with a simulator result.
   Owner: Shreya, with the team.
2. **One shared preprocessing rule for human demos** (skip the shake-out, handle flagged tracker jumps), so that every
   model sees the same input. Owner: Vidushi, with the team.
3. **Review and merge PR #38** (`load_demo(..., frame="sim")`). Owners: Shreya and Vidushi.
4. **A human-demo option in `run_eval`**, to replace the copy of its loop used here. Owner: Shreya (in progress).

---

## 2. What DITTO is and how we adapted it

### 2.1 The paper

DITTO (Heppert, Argus, Welschehold, Brox and Valada, 2024) is one-shot imitation **without any learning**. From one
demonstration it:

1. estimates how the object moved between the demo scene and the new scene, from visual correspondences (LoFTR or RAFT
   on RGB-D);
2. warps the demonstrated trajectory by that rigid transform;
3. executes the result open loop.

It was designed for **rigid objects**. Our reproduction of the paper's Table II on the authors' rigid-object data is in
Appendix B: the medians match, but the means are about twice the paper's.

### 2.2 Our version for cloth

`DittoBaseline` (`scripts/ditto_baseline/policy.py`) keeps DITTO's idea and changes only what cloth and the shared
harness require.

| | DITTO (paper) | Our version | Why |
|---|---|---|---|
| Matching the two scenes | LoFTR/RAFT correspondences on RGB | The garment's **named landmarks** (collar, shoulders, sleeve cuffs, hem corners, centerline) in the first demo frame and in the live scene | The shared `Obs` already provides landmarks, so every model gets the same perception |
| Transform | Rigid, 6 degrees of freedom | **Yaw plus translation in the table plane**, fitted with RANSAC (`geometry.ransac_rigid`) | The garment lies on the same table, so its height and tilt do not change |
| What is replayed | One end-effector trajectory | **Both hands' fingertip paths** (`Demo.hands`), with their gripper open/close signals | Folding needs two hands, and the simulator has two grippers |
| Execution | Open loop | Open loop: each step moves each hand at most 5 cm toward the next recorded point | Same as the paper; the harness's governor allows 5 cm and 0.15 rad per hand per step |

How it runs:

1. `reset(demo)` reads both hands' paths: position and gripper at every recorded sample, not only at the 11 camera
   frames.
2. The first `act(obs)` fits the transform from the demo's landmarks to the live landmarks visible in both scenes. It
   warps both paths, keeps the demo's heights, and plans the whole replay.
3. Every `act(obs)` returns one two-hand step, and `None` when the path ends.

DITTO never looks at the scene again after the first step, and it never updates any weights (`ZeroUpdatePolicy`).

### 2.3 Four versions

| Version | Factory | Fit from demo garment to live garment | In the paper? | Purpose |
|---|---|---|---|---|
| **`ditto`** | `make_policy` | Turn and shift (RANSAC) | **Yes** | **The official baseline** |
| `ditto_scale` | `make_policy_scale` | Plus one size factor (2D similarity, Umeyama 1991) | No, our extra | How much of the failure comes from garment size |
| `ditto_affine` | `make_policy_affine` | Plus a separate stretch in each direction (2D affine, least squares on all shared landmarks) | No, our extra | Whether a better fit rescues human demos, whose shirt has a different shape |
| `ditto_no_align` | `make_policy_no_align` | None | No, our extra | What the fit is worth (lower bound) |

Only `ditto` goes into the five-way comparison. The extras are labelled experiments that help explain DITTO's results.
`scripts/ditto_baseline/VERSIONS.md` explains them for teammates.

### 2.4 What human demos need (added 2026-12-04)

A human take differs from a simulator demo in five ways, and DITTO's plan handles all five.

| # | What the human take does | What DITTO does | Setting |
|---|---|---|---|
| 1 | It starts by lifting the crumpled shirt 0.5–0.7 m and shaking it out; only then does the person flatten and fold it | Skips everything up to the release that ends the last grasp lifted above 0.30 m. This applies to Flat'n'Fold demos only, because the simulator's pants fold legitimately arcs up to 0.40 m | `SHAKE_OUT_HEIGHT = 0.30` |
| 2 | The fingers close while the hand is still moving | Within one step, the simulator closes or opens a gripper **before** it moves. So DITTO first reaches the recorded point, then changes the grip on the spot | none |
| 3 | The fingertips close 1–7 cm above the table | Each grasp point is lowered to at most 1 cm (the gripper catches cloth within 2 cm) | `GRASP_HEIGHT = 0.01` |
| 4 | The fingertip estimates can dip below the table (by 8 cm in one take) | Every point is kept inside the simulator's workspace (z from 0 to 0.4 m, x and y within ±0.6 m) | `WORKSPACE_LO`, `WORKSPACE_HI` |
| 5 | A take has 98–1,000 samples (median 283), more than the 200-step limit allows | If the replay would need more than 200 actions, the path is thinned with the smallest tolerance that fits (Ramer–Douglas–Peucker on both hands together), always keeping every grasp and release point. Each trial logs the points skipped, total, kept, the tolerance and the planned actions, as Shreya asked | `MAX_ACTIONS = 200` |

**Simulator demos are unaffected.** We compared the final DITTO with the original plan on all 252 simulator plans
(7 procedures × 4 levels × 3 seeds × 3 versions), move by move, and none differ. So every simulator result in section 5
holds for this code.

This check also caught a bug before anything was pushed. The first version of rule 1 also cut the simulator's pants fold
(its arc reaches 0.40 m). The rule now applies only to Flat'n'Fold demos, and a test (`test_simulator_demos_are_never_cut`)
guards it.

---

## 3. How DITTO is tested

### 3.1 The shared harness

- **Each trial is one scene:** a procedure, a level and a seed.
- **Demo:** the scripted expert, recorded on a different scene of the same level (seed + 1000, `record_demo`).
- **Target:** the scripted expert's final state on the test scene (`template_from_demo(record_demo(...))`).
- **Model budget:** the model gets the demo, then at most **200** actions. Every action passes the safety governor: at
  most 5 cm and 0.15 rad per hand per step.
- **Success:** the final garment mask's IoU with the target is at least **0.75**, **and** every landmark is within
  **3 cm** of the target (`SUCCESS_IOU_TAU`, `SUCCESS_LANDMARK_EPS`).
- **Simulator:** the `grid` backend.
  - A closing gripper catches the cloth particles within **2 cm** of its tip.
  - Within a step, the grip changes before the move.
  - The workspace is z from 0 to 0.4 m.
- **Procedures (the 7 dev procedures):** `fold_towel_half`, `fold_towel_quarters`, `fold_napkin_triangle`,
  `fold_tshirt_basic`, `fold_tshirt_sleeves_in`, `fold_longsleeve_basic`, `fold_pants_half`.

### 3.2 Levels (`envs/garments.py`)

| Level | Garment moved by up to | Turned by up to | Size | Stiffness | Wrinkles |
|---|---|---|---|---|---|
| L0 | 1 cm | 3° | Nominal | Nominal | None |
| L1 | 5 cm | 20° | Nominal | Nominal | None |
| L2 | 5 cm | 20° | ±15% | ±30% | Yes (crumple 0.03) |
| L3 | Same ranges as L2 | | | | |

L2 and L3 have identical ranges in the current simulator, so any difference between them is seed noise.

### 3.3 Disturbances (`configs/experiment.yaml`), injected at step 10

| Disturbance | What happens |
|---|---|
| `grasp_slip` | Both grippers stay closed but drop whatever they hold |
| `cloth_displacement` | The garment is pushed 5 cm in a random direction. Since PR #35, the target moves with it |
| `partial_fold_reversal` | Cloth lying on top of a fold moves halfway back toward its flat position |
| `fabric_bunching` | A random 8 cm patch is squeezed 40% toward its centre and lifted by up to 3 cm |
| `landmark_occlusion` | One random landmark is hidden for 10 steps. Since PR #35, the cloth itself is untouched |

### 3.4 Trial counts

- **Without disturbances:** 7 procedures × 4 levels × 3 seeds = 84 trials per model. That's 21 per level, so one trial is
  about 5 percentage points.
- **With disturbances:** 84 trials per disturbance per model.

---

## 4. Data: the warehouse and the human demos

### 4.1 Release `prod-v1`

Staged from Azure (`team-dev/releases/prod-v1`): 1,531 files, 1.4 GB, manifest verified. It holds train and val only;
the sealed test split lives in a separate container.

| Source | Episodes | Size | What it is |
|---|---|---|---|
| Flat'n'Fold | 580 | 1,437 MB | Real people folding real clothes (RGB-D plus hand trackers) |
| SoftGym | 880 | 56 MB | Simulator demos made by the scripted expert |
| FoldDemo-60 | 55 | 4 MB | Sample data |

The release's Flat'n'Fold `states` and `actions` are **back-of-hand tracker poses**, not fingertips. DITTO therefore
uses Vidushi's separate fingertip package instead.

### 4.2 Human hand tracks: `human-hands-v3`

- **Tracks:** 134 two-hand fingertip tracks. A fingertip is the tracker position plus a fixed offset (about 11.6 cm),
  measured from Flat'n'Fold's own grasp annotations.
- **Landmarks:** 17 landmark files. 5 come from our earlier shirt scans and 12 were generated from upstream scans.
- **Quality check:** 32 of the 134 tracks contain a jump of more than 0.25 m between two samples (a tracker glitch).
  v3 flags them and keeps the original samples.
- **Usable for DITTO:** **7 takes** have landmarks and pass the jump check, all of them `fold_tshirt_basic`:
  `ep_flatnfold_0033`, `0041`, `0046`, `0047`, `0062`, `0146`, `0147`.
- **One take couldn't be matched:** `z2_daily_sstshirt_black_2`. Its scan exists, but there's no matching episode in the
  `prod-v1` development catalog.

| Take | Samples | Duration | Largest step between samples (raw frame) | Grasps, left / right | Landmarks visible |
|---|---|---|---|---|---|
| 0033 | 256 | 19 s | 0.19 m | 5 / 5 | 6 of 8 |
| 0041 | 260 | 19 s | 0.20 m | 5 / 5 | 7 of 8 |
| 0046 | 232 | 17 s | 0.21 m | 5 / 5 | 7 of 8 |
| 0047 | 259 | 18 s | 0.20 m | 5 / 5 | 8 of 8 |
| 0062 | 223 | 16 s | 0.22 m | 4 / 3 | 8 of 8 |
| 0146 | 230 | 17 s | 0.16 m | 5 / 4 | 7 of 8 |
| 0147 | 246 | 18 s | 0.20 m | 5 / 5 | 6 of 8 |

### 4.3 From the tracker frame to the simulator frame (PR #38)

The raw tracker frame is in metres with y up, and the table sits at y ≈ −1.266 m. The simulator uses z up, with the
table at z = 0. `load_demo(..., frame="sim")` applies one fixed transform to every Flat'n'Fold episode:

    p_sim = 0.71 · R (p_raw − (0.09, −1.266, −0.84)) + (−0.01, 0.06, 0),    R: (x, y, z) → (x, −z, y)

- **Origins:** the mean flat-shirt centre of the 17 landmark takes, and the centre of the simulator's standard T-shirt.
- **Scale 0.71:** the square root of the shirt-area ratio (simulator T-shirt over the mean human shirt). It applies to
  positions only.
- **What's converted:** positions, rotations, action deltas, hand tracks and landmarks, all together.
- **Opt-in:** `frame="raw"` stays the default, so Model 1, which was trained on the raw release, is unaffected.
- **Result on the 7 clean takes:**
  - Landmarks land on the table to within ±2.7 cm.
  - The shirt's centre lands within about 8 cm of the simulator shirt's centre.
  - The shirt measures 0.27–0.42 m wide by 0.33–0.44 m tall, against 0.26 × 0.48 m for the simulator shirt.
- **Not done by the loader:** fitting each take to a particular test scene. That is left to each model; for DITTO, it's
  the alignment step.

---

## 5. Results with simulator demos

### 5.1 Alignment matters (steps 1 and 2)

Success, with no disturbances:

| | L0 | L1 | L2 | L3 | All |
|---|---|---|---|---|---|
| **`ditto`** | 71% | 76% | 19% | 29% | **49% (41/84)** |
| `ditto_no_align` | 19% | 0% | 0% | 0% | 5% (4/84) |
| scripted expert | 76% | 86% | 81% | 71% | **79% (66/84)** |

Mean final IoU and median of the largest landmark error:

| | L0 | L1 | L2 | L3 | All |
|---|---|---|---|---|---|
| `ditto` | 0.96 / 1.0 cm | 0.95 / 1.1 cm | 0.68 / 8.1 cm | 0.75 / 5.4 cm | 0.83 / 3.3 cm |
| `ditto_no_align` | 0.81 / 7.4 cm | 0.52 / 32 cm | 0.44 / 33 cm | 0.49 / 35 cm | |
| scripted expert | 0.97 / 0.7 cm | 0.96 / 0.8 cm | 0.98 / 0.0 cm | 0.96 / 0.6 cm | 0.97 / 0.3 cm |

- **The fit is essential.** Without it, DITTO passes 5% of trials. Even at L0, where the test garment sits only 0.5–2.7 cm
  away from the demo garment, blind replay mostly fails, because a grasp must land within 2 cm of the cloth.
- **With the fit, DITTO is close to the expert at L0 and L1.** That's expected: it replays the same expert's moves,
  moved and turned. It drops at L2 and L3 (section 5.2).
- **Both use a similar number of actions:** on average 51.8 for DITTO and 50.9 for the expert.

Success by procedure (12 trials each):

| Procedure | `ditto` | `ditto_no_align` | scripted |
|---|---|---|---|
| fold_napkin_triangle | 9 | 1 | 12 |
| fold_towel_half | 8 | 2 | 12 |
| fold_pants_half | 7 | 0 | 8 |
| fold_towel_quarters | 6 | 1 | 11 |
| fold_tshirt_sleeves_in | 6 | 0 | 11 |
| fold_longsleeve_basic | 3 | 0 | 8 |
| fold_tshirt_basic | 2 | 0 | 4 |

`fold_tshirt_basic`, the procedure the human demos perform, is the hardest procedure for DITTO and for the expert alike.

### 5.2 What breaks DITTO at L2 and L3 (step 3)

We replayed the same L2 scenes with the same random draws, switching off one change at a time. Each variant resets only
that field of the scene layout to its nominal value.

| | L2 (all on) | No size change | No stiffness change | No wrinkles | Move and turn only |
|---|---|---|---|---|---|
| `ditto` | 19% | **43%** | 5% | 5% | **62%** |
| scripted | 81% | 81% | 76% | 71% | 67% |

- **Size is the main cause.** Switching off only the size change more than doubles DITTO's success. Switching off
  stiffness or wrinkles alone doesn't help while the size still varies.
- **Why size matters:** the paper's fit only moves and turns. On a shirt 15% smaller, the copied path still reaches for
  where the demo shirt's sleeve was, which is past the edge of the smaller sleeve. The gripper misses, and every later
  fold step goes wrong too. The expert doesn't have this problem, because it reads the live landmarks before every fold.
- With all three changes off, DITTO (62%) comes close to the expert (67%).
- With 21 trials per cell, treat differences of one or two trials as noise.

### 5.3 Extra: fitting the size (step 3b, `ditto_scale`)

| | L0 | L1 | L2 | L3 | All | Mean IoU |
|---|---|---|---|---|---|---|
| `ditto` (paper) | 71% | 76% | 19% | 29% | 49% | 0.834 |
| `ditto_scale` (extra) | 71% | 76% | 24% | 33% | 51% | 0.890 |
| scripted | 76% | 86% | 81% | 71% | 79% | 0.966 |

- **The shape improves:** the final shape is clearly closer to the target (IoU 0.834 to 0.890).
- **Success does not:** it gains one trial at L2 and one at L3, which is within noise. That's far below the 43% the
  "no size change" variant reached.
- **By procedure, the effect is mixed:** towel in half goes from 8 to 11 of 12, but pants in half drops from 7 to 4.
- **Why the size fit doesn't reach 43% is still open.** Two candidates:
  1. On a resized garment that is also stiffer or wrinkled, the cloth folds differently, so even a perfectly resized
     path doesn't produce the same fold.
  2. The size estimate comes from landmarks that wrinkles have moved.

### 5.4 Disturbances (steps 4 and 4b)

| | None | Fold partly undone | Fabric bunched | Landmark hidden | Grasp slip | Cloth pushed | All disturbed |
|---|---|---|---|---|---|---|---|
| **`ditto`** | 49% | 43% | 36% | **49%** | 8% | **4%** | **28%** |
| **scripted** | 79% | 46% | 54% | **77%** | 10% | **10%** | **39%** |
| `ditto`, before PR #35 | 49% | 43% | 36% | 40% | 8% | 1% | 26% |
| scripted, before PR #35 | 79% | 46% | 54% | 60% | 10% | 1% | 34% |

84 trials per cell; the first two rows are the current numbers.

- **The expert's lead shrinks.** It's 30 points without disturbances and 11 points with them. The expert also plans each
  fold in advance and never re-plans.
- **A hidden landmark costs DITTO nothing**, because DITTO reads the landmarks only at step 0 and the occlusion starts at
  step 10.
- **Neither method recovers from a grasp slip or a push.** Both are open loop. After a push, DITTO keeps folding where the
  shirt used to be. The pants fold, a single short fold, is the exception: DITTO still succeeds in 7 of 12 trials after
  a slip and 3 of 12 after a push.
- **This run uncovered two harness bugs**, which Shreya fixed in PR #35:
  1. Every disturbance also ran `sim.settle(2)`, so "landmark hidden" also moved the cloth.
  2. After a push, the target stayed where the unpushed shirt would have ended up, so almost nothing could pass.

---

## 6. Results with human demos: 0%

### 6.1 How it was run

`run_eval` cannot take human demos yet; Shreya is adding a demo-source option. So we copied its loop exactly:

- the same scenes (`fold_tshirt_basic`, L0 to L3, seeds 0 to 2, so 12 scenes);
- the same target;
- the same `run_trial`;
- the same 200-step limit.

Only the demo changes. Each of the 7 clean takes is loaded with
`load_demo(..., annotations_dir=<human-hands-v3>, frame="sim")`. Per scene, we ran:

- `ditto`, `ditto_scale` and `ditto_affine`, each with every one of the 7 human demos: 84 trials per version;
- as references on the same scenes, the scripted expert and DITTO with the usual simulator demo.

### 6.2 Results

| Version | Demo | L0 | L1 | L2 | L3 | All | Mean IoU | Best IoU | Median of largest landmark error |
|---|---|---|---|---|---|---|---|---|---|
| **`ditto`** | Human ×7 | 0/21 | 0/21 | 0/21 | 0/21 | **0% (0/84)** | 0.063 | 0.31 | 51 cm |
| `ditto_scale` | Human ×7 | 0/21 | 0/21 | 0/21 | 0/21 | 0% (0/84) | 0.102 | 0.31 | 52 cm |
| `ditto_affine` | Human ×7 | 0/21 | 0/21 | 0/21 | 0/21 | 0% (0/84) | 0.066 | 0.24 | 48 cm |
| `ditto` | Simulator | 1/3 | 1/3 | 0/3 | 0/3 | 17% (2/12) | 0.779 | 0.91 | 7.3 cm |
| `ditto_affine` | Simulator | 1/3 | 1/3 | 0/3 | 1/3 | 25% (3/12) | 0.816 | 0.91 | 7.7 cm |
| scripted | (none) | 1/3 | 2/3 | 0/3 | 1/3 | 33% (4/12) | 0.866 | 0.91 | 5.9 cm |

- **No human-demo trial comes close to the IoU threshold**, at any level: the best reaches 0.31, and 0.75 is needed.
- **The first attempt, without the shake-out skip (step 5a), was also 0 of 84**, with a mean IoU of only 0.014 for
  `ditto` (0.044 for `ditto_scale`).

### 6.3 Per take (official `ditto`, 12 scenes each)

| Take | Success | Mean IoU | Shake-out samples skipped | Samples left | Kept after thinning | Thinning tolerance | Actions used (median) |
|---|---|---|---|---|---|---|---|
| 0033 | 0/12 | 0.000 | 67 | 188 | 114 | 0.5 cm | 170 |
| 0041 | 0/12 | 0.094 | 64 | 195 | 125 | 0.5 cm | 191 |
| 0046 | 0/12 | 0.002 | 72 | 159 | 136 | 0.2 cm | 190 |
| 0047 | 0/12 | 0.113 | 66 | 192 | 117 | 0.5 cm | 170 |
| 0062 | 0/12 | 0.126 | 85 | 137 | 137 | None needed | 166 |
| 0146 | 0/12 | 0.076 | 82 | 147 | 147 | None needed | 164 |
| 0147 | 0/12 | 0.029 | 79 | 166 | 166 | None needed | 184 |

Thinning is light (at most 0.5 cm) and every replay fits within 200 actions, so **the 200-step limit is not the cause**.

---

## 7. Why 0%: the problems in detail

For DITTO to pass with a human demo, all four links below have to hold, and one broken link is enough to fail.

| # | Needed for success | With the Flat'n'Fold demos | Can DITTO fix it? |
|---|---|---|---|
| 1 | The demo starts from the same garment state as the test (a flat shirt) | Broken by the shake-out | **Yes, fixed** (section 7.1) |
| 2 | The demo garment maps onto the live garment to within about 2 cm | Broken: the shirts have different shapes | **Partly.** The extra `ditto_affine` helps, but it is not the paper's method (section 7.2) |
| 3 | The replayed grasps catch cloth | Only 25–67% do (simulator demo: 100%) | Not with open-loop replay (section 7.3) |
| 4 | The test's answer key is the fold the demo shows | **Broken: for human demos, the answer key is the scripted robot's fold, not the human's fold** | **No.** The test has to change (section 7.4) |

The diagnosis tables below come from `fold_tshirt_basic` at L0, seeds 0 to 2. Each trial uses the same loop as
`run_trial` and also records which grasps caught cloth and where the garment ended up.

### 7.1 Problem 1: the shake-out (fixed)

- **What the takes look like:** every one of the 7 takes starts with both hands lifting the crumpled shirt 47–70 cm (in
  the simulator frame) and shaking it out, during roughly the first 1–6 seconds. Only after that does the person
  flatten and fold it. The landmarks describe the **flattened** shirt.
- **Why it broke the replay:** the simulated shirt starts flat. Replaying the shake-out lifted the flat shirt to the
  workspace ceiling, carried it and dropped it, so it was crumpled before any folding began. The result was a mean IoU
  of 0.014.
- **The fix:** skip everything up to the release after the last grasp lifted above 0.30 m (section 2.4, rule 1). That
  removes 64–85 samples per take. The mean IoU rose to 0.063, but success stayed at 0%.

### 7.2 Problem 2: the shirts have different shapes

- **The shapes differ.** After the loader's fixed 0.71 scale, the human shirts have about the right area but a different
  shape: they're wider (0.27–0.42 m against 0.26 m) and shorter (0.33–0.44 m against 0.48 m). Real sleeves also angle
  down, while the simulated ones stick straight out (in the earlier phase, sleeve cuffs stayed 8–13 cm off even after a
  separate width and height scaling).
- **The paper's fit can't absorb this.** It only moves and turns, so it can't stretch one shirt into the other. It leaves
  the landmarks a median 4.5–12.3 cm off, with the worst landmark 11–27 cm off. One fit even turned the shirt by 54°.
  Both numbers are far beyond the gripper's 2 cm reach and the 3 cm success rule.
- **The `ditto_affine` extra narrows the gap.** It stretches the demo shirt separately in each direction (fitted stretches
  such as 1.22 × 1.13, 1.59 × 0.86 and 1.35 × 0.86) and brings the median error down to 1.5–5.8 cm (worst 3.3–9.1 cm).
  That's still above 2 cm in places, and it doesn't touch problems 3 and 4.

| Take | Landmark fit error, move and turn (median / worst) | Landmark fit error, affine (median / worst) | Grasps that caught cloth, `ditto` | Grasps that caught cloth, `ditto_affine` |
|---|---|---|---|---|
| 0033 | 4.9 / 14.2 cm | 1.9 / 5.7 cm | 15 of 24 | 12 of 24 |
| 0041 | 5.6 / 11.4 cm | 2.4 / 5.5 cm | 9 of 24 | 6 of 24 |
| 0046 | 4.5 / 20.4 cm | 1.5 / 3.3 cm | 9 of 24 | 7 of 24 |
| 0047 | 6.2 / 15.7 cm | 4.2 / 8.6 cm | 6 of 24 | 6 of 24 |
| 0062 | 6.6 / 11.0 cm | 3.0 / 6.7 cm | 6 of 15 | 9 of 15 |
| 0146 | 12.3 / 20.8 cm | 5.8 / 9.1 cm | 14 of 21 | 12 of 21 |
| 0147 | 6.8 / 27.1 cm | 3.9 / 7.5 cm | 15 of 24 | 12 of 24 |
| Simulator demo | Exact (same shirt) | | 12 of 12 | |

Values are averaged over seeds 0 to 2 at L0; grasps are summed over the three trials.

### 7.3 Problem 3: many grasps catch no cloth

- **The numbers:** with the simulator demo, 12 of 12 grasps catch cloth. With the human demos, 25–67% do under `ditto`
  and 25–60% under `ditto_affine`. **A better fit does not raise this rate.**
- **Likely reasons**, which we have not measured separately:
  1. The remaining fit error is larger than the gripper's 2 cm reach.
  2. The fingertip positions are estimates: the back-of-hand tracker plus a fixed 11.6 cm offset. In take 0062, the
     estimate dips 8 cm below the table.
  3. Many human grasps aren't folds at all, but smoothing, patting or sliding the shirt (labelled `tiny`, `off_shirt`
     or `other` in section 7.4). They touch the table or the shirt's edge.
  4. Once an early fold goes differently, later grasp points no longer have cloth under them.
- **An embodiment gap sits underneath:** a human pinches with fingers and friction, while the simulated gripper only
  catches the particles within 2 cm of one point.

### 7.4 Problem 4 (decisive): the answer key does not match the human demo's fold

**What the project asks.** ZUPA's models watch one demo and must fold a new garment the way the demo shows. A fair test
therefore checks the result against the fold **in the demo**.

**What the test does.** The answer key (the target) is made by the scripted robot, which folds the test garment with the
procedure's script, whatever the demo shows. For `fold_tshirt_basic` (`envs/scripted.py`, `_SLEEVES_IN + _BODY_UP`), the
script does:

1. the left sleeve cuff onto the centerline;
2. the right sleeve cuff onto the centerline;
3. both hands pinch between the collar and each shoulder and fold the top of the shirt **down onto the hem**.

With a simulator demo, the demo is this same scripted fold, so the demo and the answer key agree. With a human demo they
don't, as the next table shows.

**What the human demos show.** We labelled every grasp after the shake-out in each take's own shirt frame (a: left to right;
b: hem to collar; the body spans about −0.5 to 0.5). The rules are those of `flatnfold/segments.py`, plus `half_down`:

- `side_in_L` / `side_in_R`: one hand brings a side inward;
- `half_up`: both hands go from the hem side toward the collar;
- `half_down`: both hands go from the collar side toward the hem;
- `sideways`: both hands cross the shirt's centre line;
- `tiny`, `off_shirt`, `other`: not a fold (patting, sliding, smoothing).

| Demo | Grasps after the shake-out, in order | Body folds |
|---|---|---|
| **Simulator demo (the target's fold)** | side_in_L, side_in_R, **half_down** (both hands) | **half_down** |
| 0033 | other, tiny, side_in_L, side_in_R, **half_up** (both), sideways (both) | half_up, sideways |
| 0041 | other, tiny, side_in_L, side_in_R, **half_up** (both), sideways (both) | half_up, sideways |
| 0046 | off_shirt, other, **half_up** (both), off_shirt (both), sideways (both) | half_up, sideways |
| 0047 | other, off_shirt, **half_up** (both), off_shirt (both), sideways (both) | half_up, sideways |
| 0062 | side_in_R, side_in_L, **half_up** (both), side_in_L | half_up |
| 0146 | other, **half_up** (both), half_down (both), sideways (both) | half_up, half_down, sideways |
| 0147 | other, other, **half_up** (both), half_down (both), tiny (both) | half_up, half_down |

- **All 7 humans fold the body hem-up**, the opposite direction to the answer key's collar-down fold.
- **5 of 7 add a sideways fold**, which the target doesn't have.
- **2 of 7 fold the body twice.**
- **None of the 7 demos shows the answer key's fold.**

**What that does to the score.** The table below shows where the garment ends up, along the flat shirt's length from
the collar end (0) to the hem end (1). Area is relative to the flat shirt (1.0).

| | Success | IoU with target | Largest landmark error | Garment area | Centre along the shirt |
|---|---|---|---|---|---|
| **Target** (scripted fold) | | | | **0.34** | **0.86 (hem end)** |
| Do nothing | 0/3 | 0.25 | 52 cm | 1.00 | 0.38 |
| scripted | 1/3 | 0.89 | 6 cm | 0.36 | 0.87 |
| `ditto`, simulator demo | 1/3 | 0.89 | 6 cm | 0.36 | 0.87 |
| `ditto`, 0033 | 0/3 | 0.00 | 52 cm | 0.30 | 0.16 |
| `ditto`, 0041 | 0/3 | 0.08 | 47 cm | 0.37 | 0.42 |
| `ditto`, 0046 | 0/3 | 0.00 | 58 cm | 0.38 | 0.18 |
| `ditto`, 0047 | 0/3 | 0.10 | 50 cm | 0.72 | 0.32 |
| `ditto`, 0062 | 0/3 | 0.20 | 50 cm | 0.64 | 0.38 |
| `ditto`, 0146 | 0/3 | 0.08 | 34 cm | 0.22 | 0.58 |
| `ditto`, 0147 | 0/3 | 0.02 | 50 cm | 0.52 | 0.27 |
| `ditto_affine`, the same 7 takes | 0/21 | 0.00–0.13 | 41–52 cm | 0.30–0.73 | 0.07–0.57 |

- **The replays do fold:** the garment shrinks to 0.22–0.73 of its flat area.
- **They fold the way the demo shows**, which puts the folded garment at the collar end or in the middle (0.16–0.58).
  The answer key lies at the hem end (0.86).
- **Folding as much as the target doesn't help.** The replays that fold about as much as the target (0033 at 0.30 and
  0046 at 0.38, against 0.34) sit at the opposite end and score IoU **0.00**.
- **Copying the human is worse than doing nothing** under this target: 0.00–0.20, against 0.25 for not moving at all.
- **So a model that copies the demo correctly is marked as failing.** Even perfect alignment and perfect grasps
  couldn't pass. The same holds for every model given these demos, not only DITTO.
- **This matches the earlier phase** (Appendix B, part B). There the takes showed 4–7 grasps in different orders, which
  is why the target was then built from the human's own moves (DITTO reached 7% with that protocol).

**Why the test is set up this way.** When we asked, Shreya explained that the human demo is the model's input, not the
answer key, because its final shape is real cloth, in a different frame and at a different size, so it can't be compared
with a simulator result. That concern is valid, and the recommended fix in section 7.7 keeps it: the answer key stays a
simulator result, but of the demo's fold.

### 7.5 Contributing: the T-shirt fold is hard even for the references

On the same 12 scenes, the scripted expert passes 4 of 12 and DITTO with the simulator demo 2 of 12. At L0 the expert
reaches IoU 0.89, but its largest landmark error is about 6 cm, against the 3 cm needed. So for the T-shirt, the landmark
rule is strict, and even a perfect transfer of a matching human fold would be capped near these numbers.

### 7.6 Contributing: data limits

- Only 7 clean takes, one garment type, one procedure.
- 32 of the 134 tracks contain tracker jumps, and only 17 takes have landmarks.
- Fingertips are estimated from the back-of-hand tracker.
- Camera frame times are spread evenly over each track, so exact synchronisation is not guaranteed.
- Each take's landmarks come from one scan of the flat shirt and are attached to every demo frame; they're not tracked
  over time.

### 7.7 What could change the result

**Recommended: an answer key that follows the demo's fold** (fixes problem 4).

1. Label the fold steps each human take performs. The rules in section 7.4 already do this automatically; take 0033,
   for example, is sleeves in, hem up, sideways.
2. Have the scripted robot perform those same steps on the test garment in the simulator.
3. Use its final shape as the answer key for that demo's trials.

The answer key is still a simulator result, at the simulator's size and in its frame, and it now shows the fold the model
was asked to copy. The scripted robot already folds from named landmarks to named landmarks, so the human steps fit its
existing fold format: "hem up", for instance, is the hem corners onto the shoulders. Owner: Shreya, with the team.

Other options:

| Option | Fixes problem | Who | Notes |
|---|---|---|---|
| B. Only pair a procedure with human takes whose fold matches its script (needs fold labels in the warehouse) | 4 | Vidushi (labels), Shreya | Simple, but none of today's 7 clean takes matches `fold_tshirt_basic` |
| C. Score against the human's own moves, replayed with the true placement (the earlier phase's protocol) | 4 | Shreya and the team | Also fair, but the answer key then depends on the human's exact path, not only on the fold steps |
| D. Make the simulated T-shirt's proportions closer to real shirts | 2, partly 3 | Shreya | Garment mesh |
| E. One shared preprocessing rule for human demos (shake-out skip, flagged jumps) | 1 and data | Vidushi and the team | Small; DITTO already does it on its side |
| F. More clean takes with landmarks | Data | Vidushi | |

With a fair answer key, problems 2 and 3 remain, so DITTO's human-demo score would most likely stay low. The point of
the fix is that the number then measures DITTO.

DITTO itself stays an open-loop copy of the demo. Re-grasping or re-planning would make it a different method.

---

## 8. Issues found along the way, and their status

| Issue | Found during | Status |
|---|---|---|
| The two-gripper simulator was lost in a merge | Setup, 2026-11-27 | Restored by Shreya (PR #31) |
| `Demo.hands` was not filled from the warehouse | Setup | `load_demo` fills it from fingertip sidecars (Vidushi, PR #32) |
| `landmark_occlusion` also moved the cloth (`settle(2)`) | Step 4 | Fixed by Shreya (PR #35) |
| The `cloth_displacement` target didn't move with the cloth | Step 4 | Fixed by Shreya (PR #35) |
| 32 of 134 hand tracks had jumps over 0.25 m, yet the release marked them as passing QC | Data check, 2026-12-02 | Flagged in `human-hands-v3` (Vidushi) |
| Only 5 takes had landmarks | Data check | 17 in v2/v3 (Vidushi) |
| The staged data folders weren't git-ignored | Data download | Fixed by Vidushi (PR #36) |
| Human data is in the tracker frame, the simulator is z up | Data check | `load_demo(frame="sim")`, PR #38 (ours, open) |
| Every Flat'n'Fold take starts with a shake-out | Step 5a | Handled in DITTO; a shared rule is proposed |
| The simulator grips before it moves within a step | Step 5 | Handled in DITTO; relevant to any model that replays paths |
| For human demos, the test's answer key is the scripted robot's fold, not the demo's fold | Step 5c | **Open, team decision** |
| Our shake-out skip also cut the simulator's pants fold | Report check, 2026-12-04 | Fixed before pushing; test added |

---

## 9. Limitations

1. **Grid simulator only.** DITTO hasn't been run on the SoftGym backend.
2. **Few trials:** 21 trials per level cell (one trial is about 5 points) and 12 scenes for the human-demo references, so
   treat small differences as noise.
3. **Perfect perception:** the simulator gives exact landmarks. Real perception would make every DITTO version's fit
   worse.
4. **Narrow human-demo test:** 7 takes, one procedure, one garment type, run with our copy of the `run_eval` loop until
   `run_eval` takes human demos.
5. **Frame constants:** the conversion constants (origins, 0.71 scale) come from the 17 landmark takes.
6. **DITTO-side choices:** the human-demo handling in section 2.4 is decided on DITTO's side. A shared rule may change
   it.
7. **Diagnosis scope:** the tables in section 7 use L0, seeds 0 to 2 (21 trials per version), not all levels.
8. **Earlier phase:** the limitations listed in Appendix B still apply to the Table II reproduction.

---

## 10. Decisions needed and next steps

| # | Item | Who |
|---|---|---|
| 1 | Make the answer key for human-demo trials follow the demo's fold (recommended option in section 7.7) | Shreya and the team |
| 2 | Agree one preprocessing rule for human demos (shake-out, flagged jumps) | Vidushi and the team |
| 3 | Review and merge PR #38 | Shreya, Vidushi |
| 4 | Add the demo-source option to `run_eval` | Shreya |
| 5 | Re-run the human-demo trials through `run_eval` once items 1 and 4 are done | Sujith |
| 6 | Push the DITTO code described here, after review | Sujith |
| 7 | Optional: find out why `ditto_scale` reaches 24% at L2 when "no size change" reaches 43% | Sujith |
| 8 | Ask the DITTO authors which statistic produced Table II (from the earlier phase) | Sujith |

---

## 11. Code, tests and settings

### 11.1 Files

| File | What changed |
|---|---|
| `scripts/ditto_baseline/policy.py` | `DittoBaseline` (two hands, landmark alignment, open-loop replay), the four factories, human-demo handling (section 2.4) |
| `scripts/ditto_baseline/geometry.py` | `fit_rigid(..., with_scale)` for `ditto_scale`, `fit_affine_plane` for `ditto_affine`, and `plane_scale` (the size factor of any fit) |
| `scripts/ditto_baseline/VERSIONS.md` | For teammates: what each version is and why the extras exist |
| `tests/models/test_ditto.py` | 14 tests (listed below) |
| `scripts/ditto_baseline/experiments/` | The scripts behind every result in this report (Appendix A.6) |
| `scripts/ditto_baseline/two_hand_results/` | The raw results: per-trial CSVs and summaries, with an index `README.md` |
| PR #38: `scripts/interfaces/frames.py`, `scripts/interfaces/loaders.py`, `tests/pipeline/test_frames.py`, `docs/WAREHOUSE_DESIGN_STRATEGY.md` | The opt-in simulator frame for `load_demo`, with 7 tests |

### 11.2 DITTO tests (`tests/models/test_ditto.py`)

1. `test_reset_needs_hand_tracks`: refuses a demo without two hand tracks.
2. `test_factory_returns_ditto`: the factory gives the official version.
3. `test_same_scene_replay_reproduces_the_demo`: on the demo's own scene, DITTO's actions equal the expert's (within
   1e-6), and the trial succeeds.
4. `test_actions_use_both_hands_within_limits`: both hands move, and every step stays within the 5 cm limit.
5. `test_alignment_maps_demo_shirt_onto_live_shirt`: at L1, the fit brings the median landmark error under 1 cm.
6. `test_no_align_replays_the_recorded_path`: the no-fit extra replays the path unchanged.
7. `test_scale_fit_recovers_size_turn_and_shift`: the size fit recovers a known size, turn and shift.
8. `test_scale_version_fits_garment_better_on_l2`: on a resized L2 garment, the size fit matches better.
9. `test_long_human_path_is_thinned_to_fit_and_keeps_every_grip_change`: an 800-sample path fits 200 actions, with every
   grip change kept.
10. `test_grips_change_on_the_spot_and_grasps_land_on_the_cloth`: grips change only on the spot, every grasp is at most
    1 cm above the table, and the hands never go below it.
11. `test_human_shake_out_is_skipped`: a shake-out lift is skipped.
12. `test_affine_fit_recovers_separate_stretch_and_keeps_heights`: the affine fit recovers a known stretch and leaves
    heights alone.
13. `test_affine_version_fits_a_differently_shaped_demo_shirt`: on a demo shirt 1.4× wider and 0.8× as long, only the
    affine extra lines it up.
14. `test_simulator_demos_are_never_cut`: the simulator's pants fold, which lifts to 0.40 m, is not cut.

Full suite: 163 passed, 2 skipped (the 2 skipped tests need `torch`).

### 11.3 Settings

| Setting | Value | Where |
|---|---|---|
| RANSAC fit | Turn and shift; seeded per trial | `geometry.ransac_rigid` |
| Waypoint reached | Within 1 mm | `REACH_TOL` |
| Gripper closed | Value ≥ 0.5 | `GRIP_CLOSED` |
| Grasp height (human demos) | At most 1 cm | `GRASP_HEIGHT` |
| Action budget | 200 | `MAX_ACTIONS` (from `experiment.yaml`) |
| Thinning tolerances tried | 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10 cm | `THIN_TOLS` |
| Shake-out height (Flat'n'Fold only) | 0.30 m | `SHAKE_OUT_HEIGHT` |
| Step limits | 5 cm, 0.15 rad per hand per step | `MAX_D_POS`, `MAX_D_ROT` |

---

## Appendix A. How to reproduce

Set up the environment from `environment.yml`, then run `pip install -e ".[dev,warehouse]"`. Run everything from
`scripts/` with `PYTHONPATH=.`.

**A.1 Simulator demos, no disturbances (steps 1, 2 and 3b), about 20 minutes:**

```python
from pathlib import Path
from eval.run import combine, resolve, run_eval, write_results

out = Path("../results/ditto_sim")
res = run_eval([resolve("ditto_baseline.policy:make_policy"),
                resolve("ditto_baseline.policy:make_policy_scale"),
                resolve("ditto_baseline.policy:make_policy_no_align"),
                resolve("scripted")],
               levels=["L0", "L1", "L2", "L3"], seeds=[0, 1, 2], perturbations=[])
write_results(res, out)
combine(out)
```

**A.2 Disturbances (step 4b), about 50 minutes, using the `experiment.yaml` defaults:**

```bash
python -m eval.run --policy ditto_baseline.policy:make_policy --policy scripted --out ../results/ditto_perturbations
```

**A.3 L2 ablation (step 3).** This switches off one L2 change at a time on the same random draws. Nothing in the team's
code is edited; the variants exist only in this snippet.

```python
import dataclasses
import envs.cloth_env as cloth_env
from envs.garments import sample_layout as _sample_layout, scene_seed as _scene_seed
from eval.run import resolve, run_eval

VARIANTS = {"L2": {}, "L2-no_size": {"scale": 1.0}, "L2-no_stiffness": {"stiffness": 1.0},
            "L2-no_wrinkles": {"crumple": 0.0},
            "L2-move_only": {"scale": 1.0, "stiffness": 1.0, "crumple": 0.0}}
cloth_env.scene_seed = lambda pid, level, seed: _scene_seed(pid, "L2" if level in VARIANTS else level, seed)
cloth_env.sample_layout = lambda level, rng: (
    dataclasses.replace(_sample_layout("L2", rng), **VARIANTS[level]) if level in VARIANTS
    else _sample_layout(level, rng))
res = run_eval([resolve("ditto_baseline.policy:make_policy"), resolve("scripted")],
               levels=list(VARIANTS), seeds=[0, 1, 2], perturbations=[])
```

**A.4 Staging the human demos:**

```bash
az login --use-device-code        # an account with read/list on team-dev (zupawarehouse01)
python warehouse_design/azure_warehouse/azure_blob_warehouse.py stage-local --release prod-v1 --dest ../data/warehouse
python -m warehouse_design.annotation_release stage --release ../data/warehouse/releases/prod-v1 \
    --annotations ../data/warehouse-annotations-v3 --version human-hands-v3
```

**A.5 Human demos (steps 5 and 5b)**, the same loop as `run_eval`, with only the demo swapped. About 22 minutes for
`ditto` plus `ditto_scale`.

```python
from pathlib import Path
from ditto_baseline.policy import make_policy, make_policy_affine, make_policy_scale
from envs import make_env
from envs.scripted import record_demo, template_from_demo
from eval.harness import run_trial
from interfaces.loaders import load_demo

data = Path("../data")
demos = {e: load_demo("fold_tshirt_basic", episode_id=f"ep_flatnfold_{e}",
                      prod_dir=data / "warehouse/releases/prod-v1",
                      annotations_dir=data / "warehouse-annotations-v3", frame="sim")
         for e in ["0033", "0041", "0046", "0047", "0062", "0146", "0147"]}
env = make_env("grid")
for level in ["L0", "L1", "L2", "L3"]:
    for seed in [0, 1, 2]:
        target = template_from_demo(record_demo(env, "fold_tshirt_basic", level, seed))
        for take, demo in demos.items():
            for make in (make_policy, make_policy_scale, make_policy_affine):
                pol = make(seed)
                rec = run_trial(pol, env, demo, "fold_tshirt_basic", level, seed, target, max_steps=200)
                print(level, seed, take, pol.name, rec.success, round(rec.final_iou, 3),
                      pol.points_skipped, pol.points_total, pol.points_kept, pol.planned_actions)
```

**A.6 All experiment scripts and raw results.** Every run in this report has a script in
`scripts/ditto_baseline/experiments/` and its raw results (per-trial CSVs and summaries) in
`scripts/ditto_baseline/two_hand_results/`. The index in `two_hand_results/README.md` maps each step to its script and
folder. Run the scripts from `scripts/` with `PYTHONPATH=.`; each one rewrites its results folder. The diagnosis in
section 7 is `step5c_diagnosis.py`, and the check that simulator plans are unchanged is `verify_sim_unchanged.py`.

---

## Appendix B. Earlier phase (2026-11-10): Table II reproduction and one-hand prototype

The report below is the 2026-11-10 version, unchanged except that its headings sit two levels deeper. Part A
(Table II) is still the current state of the paper reproduction. Part B (the one-hand Flat'n'Fold prototype) was the earlier route to human demos; sections 2 to 7 above
replace it for the shared harness. Paths refer to the layout at that time.

### DITTO baseline: honest status report

ZUPA, SJSU DATA 298A, Team 4. Owner: Sujith Dugyala. Linear: 298-66 (part A), 298-81 (part B), 298-82 (this report).
Date: 2026-11-10. Nothing in this report has been reviewed by the team yet.

#### 1. Summary

| Part | Question | Status | One-line answer |
|---|---|---|---|
| A. Table II reproduction (298-66) | Does the authors' DITTO code give the paper's numbers? | **Partial** | Medians match Table II; means are about 2x the paper's. Cause unknown. |
| B. Real human demos (Flat'n'Fold, 298-81 with some changes) | Given one real human t-shirt fold, does DITTO place the moves correctly on a new shirt? | **Works, first results** | Placement is accurate (median 2.7 cm, 0.015 rad), but the fold rarely succeeds (7%), and the fold score is too sensitive to trust. |

What this means for ZUPA: in part B, DITTO **places** the demonstrated motion well but open-loop replay **does not reliably finish the fold** on cloth. That is the motivating result the baseline is meant to give ("does trajectory-level transfer survive a deformable object?"). It is a first result from a rough simulator and 6 demos, not a final number.

Two names are used on purpose:
- **DITTO**: the authors' pipeline (LoFTR/RAFT correspondences on RGB). Only part A runs it.
- **DITTO-adapted**: our version for cloth. It aligns the demo to the live scene from **garment landmarks** with RANSAC (yaw + translation) and replays the demonstrator's hand track open loop. Part B uses it. It is not a reproduction of the paper.

#### 2. Part A: Table II reproduction on rigid objects (298-66)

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

#### 3. Part B: real human demos from Flat'n'Fold (298-81, with some changes)

298-81 was planned as "run DITTO through the shared evaluation harness". It changed: the demonstrations are real human folds from Flat'n'Fold instead of the simulator's scripted fold, and the simulator has two grippers because the humans fold with both hands. The shared harness, simulator and `Action` schema are not changed.

Not part of the official five-way comparison: it uses **two grippers** (the other conditions use one) and a target built from the human's own moves.

##### 3.1 Data

- Flat'n'Fold `human_sstshirt_135-148_2026-10-27.zip` (12.3 GB). The download stopped at about 6.5 GB, so only the first **7 complete takes** were extracted (black_2, green_1, green_2, grey_1, grey_2, greyad_1, greyad_2); the 8th (whitenf_1) is cut off.
- Each take: about 15-23 s, 210-330 frames of RGB + depth, left/right hand trackers with a 0/1 gripper signal.
- Flat'n'Fold `Grasping_Point` set: `combined_all_gripper_changes.csv` and masked point clouds of the shirt. **42 scans** match these 7 takes (one just before each annotated grasp).
- Both come from the same tracker recordings, so they are not independent of each other.

##### 3.2 Pipeline (code in `flatnfold/`)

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

##### 3.3 Results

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

##### 3.4 What was tried and dropped

- A scripted 4-step t-shirt fold as the success target (`sim_fold4.py`, then a two-hand version in `two_hand.py`). Dropped because the number of steps must come from the human (takes have 4-7 grasps and differ in order), so the target is now built from the human's own moves. The two-hand scripted fold is still useful as a check: after fold 4 the shirt covers 6.9-7.0k px at L0/L1 with two grippers (ideal 6.9k) against 7.4-8.9k with one; neither is clean at every level (L2/L3: 5.9-8.2k with two, 5.8-9.4k with one).
- Labelling grasps as side-in / half / sideways (`segments.py`): kept for description only. Three takes fit side-in, side-in, half, sideways exactly; greyad_2 has no sideways fold; greyad_1 and grey_2 contain moves that slide the shirt.

#### 4. Honest limitations

1. Grid simulator only; its own documentation says it is "good for pipeline tests; not for reported numbers". SoftGym has not been run, and Isaac Sim is out of scope for 298A.
2. Six human demos, one garment type (short-sleeve t-shirt), one dataset. FoldDemo-60 (the team's own recordings) is not available yet.
3. Live landmarks in the simulator are perfect; real perception would make DITTO's error larger.
4. The target and DITTO replay the same human moves, so part B measures **placement**, not whether the human's fold was good.
5. Part B uses two grippers and is not comparable with the one-gripper five-way comparison.
6. Fold success is unstable to 1-3 cm shifts (section 3.3).
7. Table II is only partially reproduced (means about 2x).
8. Team documents disagree on whether the DITTO paper reports task-success rates (README: none; two-semester plan: a 79% warping success over 150+ robot runs). Check the paper before the final report.

#### 5. Open items

| Item | Owner / needs |
|---|---|
| Ask the DITTO authors which statistic and code version gave Table II | Sujith |
| Decide whether two grippers join the shared simulator and `Action` (part B is a working prototype; the architecture's V2 contract already plans two tools) | Team, Shreya |
| Run on SoftGym once it works; add a t-shirt there | Shreya, Sujith |
| More human demos: finish the Flat'n'Fold download, or FoldDemo-60 | Sujith, team |
| A fold score that is stable to small shifts (e.g. success over a small band of placements) | Sujith |
| Confirm the college robots (which arm, how many) | Team, professor |

#### 6. Where everything is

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

#### 7. How to rerun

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
