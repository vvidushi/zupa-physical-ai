# DITTO versions: what each one is, and why the extras exist

Owner: Sujith. Code: `policy.py` (one class, `DittoBaseline`, four factories). Alignment maths: `geometry.py`.

## The short version

| Version | Run it with | What it does | In the paper? | Use it for |
|---|---|---|---|---|
| **`ditto`** | `ditto_baseline.policy:make_policy` | Moves and turns the demo's hand paths to fit the new garment, then replays them | **Yes**: this is DITTO | **The official baseline numbers** |
| `ditto_scale` | `ditto_baseline.policy:make_policy_scale` | Same, but also **resizes** the hand paths to the garment's size | **No**: our extra | Analysis only: how much of DITTO's failure is caused by garment size |
| `ditto_affine` | `ditto_baseline.policy:make_policy_affine` | Same, but also **stretches width and length separately**, for a demo garment of a different shape | No: our extra | Analysis only: whether a better fit rescues human demos |
| `ditto_no_align` | `ditto_baseline.policy:make_policy_no_align` | Replays the hand paths exactly as recorded, with no fitting | No: our extra | Analysis only: how much the fitting step is worth |

**Only `ditto` goes in the main five-way comparison.** The three extras are labelled experiments that help explain DITTO's results. They are not a better baseline.

## How DITTO works (all versions)

DITTO learns nothing and never updates weights. Given one demonstration:

1. **Read the demo.** Take both hands' paths from `Demo.hands`: where each fingertip was, and when each gripper closed or opened, at every recorded step.
2. **Fit the demo garment to the live garment.** Compare the garment's named points (collar, shoulders, sleeve cuffs, hem corners, ...) in the first demo frame with the same points in the live scene. RANSAC finds one transform that maps one onto the other while ignoring bad matches.
3. **Move the hand paths with that transform**, then replay them open loop. Each step moves each hand at most 5 cm and opens or closes the grippers where the human did. DITTO never looks again while replaying.

The versions differ only in step 2.

## Why we added `ditto_scale`

**The problem we found.** Through the shared harness (simulator demos, 7 dev procedures, seeds 0-2), official DITTO does well when the garment is only moved and turned, but badly once garments change size:

| | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| `ditto` | 71% | 76% | 19% | 29% |
| scripted reference | 76% | 86% | 81% | 71% |

L2 and L3 add three changes on top of L1: garment **size** (±15%), **stiffness** (±30%) and **wrinkles**. (In the simulator, L2 and L3 use identical scene settings, so their difference is seed noise.)

**Which change hurts.** We re-ran the same L2 scenes with one change switched off at a time (`ditto_baseline/helper_scripts/step3_l2_ablation.py` in Sujith's local folder):

| Same L2 scenes, with ... | all on | no size change | no stiffness change | no wrinkles | move + turn only |
|---|---|---|---|---|---|
| `ditto` | 19% | **43%** | 5% | 5% | **62%** |
| scripted | 81% | 81% | 76% | 71% | 67% |

Turning off **size** alone more than doubles DITTO's success. Turning off stiffness or wrinkles alone does nothing while size still varies. With all three off, DITTO is close to the scripted reference. So **garment size is the main cause**; stiffness and wrinkles add a smaller extra cost.

**Why size matters.** The paper's fit only moves and turns. If the live shirt is 15% smaller, the copied hand path still reaches for where the demo shirt's sleeve was, which is past the edge of the smaller sleeve. The gripper only catches cloth within 2 cm, so it misses, and every later fold step goes wrong too. The scripted reference doesn't have this problem because it reads the live garment's points before every fold.

**What `ditto_scale` changes.** In step 2 it also fits **one size factor** in the table plane: a 2D similarity transform (turn + size + shift; Umeyama, 1991), instead of a rigid one (turn + shift). The hand paths are shrunk or stretched to the live garment. Heights are never scaled, because the garment lies on the same table.

**How we expected it to help.** Grasps land on the garment again when it's a different size, so L2/L3 should move toward the "no size change" numbers above. L0/L1 should be unchanged, because the size factor there is about 1. (The results below show it helped less than expected.)

**Why it's not the official baseline.** The DITTO paper (Heppert et al., 2024) fits a rigid motion only, because its objects are rigid. Adding a size fit changes the method. Reporting it as "DITTO" would make the baseline look better than the published method. We keep it as a separate, clearly named row that answers: *how much of trajectory transfer's failure on cloth is about garment size?*

**Results** (`ditto_baseline/helper_scripts/step3b_size_correction.py`):

| | L0 | L1 | L2 | L3 | All | Mean final IoU |
|---|---|---|---|---|---|---|
| `ditto` (paper) | 71% | 76% | 19% | 29% | 49% | 0.834 |
| `ditto_scale` (extra) | 71% | 76% | 24% | 33% | 51% | 0.890 |
| scripted reference | 76% | 86% | 81% | 71% | 79% | 0.966 |

**What this shows (honest reading):**

- L0/L1 are identical, as expected: there the garment's size doesn't change.
- **Success at L2/L3 barely moves**: +1 trial each, which is within noise (1 trial = 5%). It is far below the 43% that "no size change" gave in the ablation.
- **The final shape is clearly closer to the target**: mean IoU 0.834 → 0.890. So the size fit does put the folds in better places, just usually not close enough to pass the strict success rule (every garment point within 3 cm).
- By procedure it is mixed: towel half 8 → 11 of 12, but pants half 7 → 4 of 12.

**So: fitting size helps the shape, but does not fix DITTO on resized garments.** Why the gap to the ablation remains is **not yet known**. Two candidates to check next:

1. On a resized *and* stiffer or wrinkled garment, the cloth itself folds differently, so even a perfectly resized hand path doesn't produce the same fold.
2. The size estimate comes from garment points that wrinkles have moved, so the estimated size may be off.

Until that's checked, the safe conclusion for the report is: *DITTO's failure on L2/L3 is mostly about garment size, and a simple size fit on the trajectory recovers some of the shape but not task success.*

## Why we added `ditto_no_align`

It replays the recorded hand paths with no fitting at all, which is the lower bound. Comparing it with `ditto` shows what the fitting step is worth:

| | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| `ditto_no_align` | 19% | 0% | 0% | 0% |
| `ditto` | 71% | 76% | 19% | 29% |

Even at L0, where the garment only differs by 0.5-2.7 cm, blind replay mostly fails, because grasps need to land within 2 cm.

## Human demonstrations: data preparation

Real human demos are loaded with `load_demo(..., annotations_dir=..., frame="sim")` (PR #38). The human data uses a different frame (up = y, not z) and a bigger shirt, so the loader turns, moves and shrinks it (one fixed factor, 0.71). That conversion is **data preparation**, the same for every version and every model. It is separate from `ditto_scale` and `ditto_affine`, which fit the demo garment to the live garment during the test.

## Caveats

- The sections above use **simulator demos** (`record_demo`). Human-demo results are in the last section.
- 21 trials per cell: one trial = 5 percentage points, so treat small differences as noise.
- The garment points in the simulator are perfect. Real perception would make every version's fit worse.

## Human demos: what we found, and why we added `ditto_affine`

Run on the 7 clean Flat'n'Fold demos of `human-hands-v3` (0033, 0041, 0046, 0047, 0062, 0146, 0147), loaded with
`load_demo(..., frame="sim")`, on `fold_tshirt_basic` L0-L3 x seeds 0-2 with the harness's usual target and 200-step
limit (84 trials per version). Every version first skips the take's shake-out, grips on the spot, grasps on the cloth
and thins the path to fit 200 actions (see the `policy.py` docstring); simulator demos are unaffected by these.

| | Demo | Success | Mean final IoU |
|---|---|---|---|
| `ditto` (paper) | human | 0% (0/84) | 0.063 |
| `ditto_scale` (extra) | human | 0% (0/84) | 0.102 |
| `ditto_affine` (extra) | human | 0% (0/84) | 0.066 |
| `ditto` | simulator | 17% (2/12) | 0.779 |
| scripted reference | simulator | 33% (4/12) | 0.866 |

**Why we added `ditto_affine`.** With `ditto`, the demo shirt and the live shirt don't line up: the simulator T-shirt
is long and narrow (body 0.26 x 0.48 m) and the human shirts, even after the frame conversion, are wider and shorter
(0.27-0.42 x 0.33-0.44 m). A move-and-turn fit leaves the landmarks a median 4.5-12.3 cm off (worst landmark 11-27 cm),
far more than the gripper's 2 cm reach. `ditto_affine` fits a 2D affine map (turn, shift, separate stretch per
direction; least squares on all shared landmarks) to test whether a better fit rescues human demos.

**What it showed** (L0, seeds 0-2; details in `REPORT.md`, section 7). The fit improves: landmarks a median
1.5-5.8 cm off (worst 3.3-9.1 cm). But it does **not** make more grasps catch cloth (25-60% with `ditto_affine`,
25-67% with `ditto`; the simulator demo catches 12 of 12), and success stays 0%. The decisive reason is the test's answer key, not
the fit. For any demo, the harness's target is the scripted robot's fold for the procedure. With a human demo that is
not the fold the demo shows: the script folds the collar down onto the hem, while all 7 humans fold the hem **up** onto
the collar, and 5 of 7 then fold sideways. So a replay that copies the demo correctly leaves the folded shirt at the
collar end or in the middle, while the target is at the hem end. Doing nothing scores IoU 0.25 against that target;
the human replays score 0.00-0.20.

**So, for the report:** DITTO with human demos scores 0% under the current protocol, mainly because the test's
answer key is the scripted robot's fold, not the fold the human demo shows (and, secondarily, because the shirts differ
in shape and many grasps miss). This would hit any model that imitates a human demo faithfully. The recommended fix is a
test change, not a DITTO change: have the scripted robot perform the demo's fold steps on the test garment and use that
as the answer key (`REPORT.md`, section 7.7).
