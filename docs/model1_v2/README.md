# Model 1 v2: closing the gap to DITTO

**Owner:** Zoheb · **Status:** final run reported (matched scenes 0-2, Dec 10 2026)

Model 1 v1 (ACT on Azure prod-v1) scored 0/504 on the matched grid harness. v2 keeps what
Model 1 is (a demo-conditioned action-chunking transformer over the frozen ResNet-18
encoder, zero weight updates at test time) and fixes why it failed. This note records
what was wrong, what changed, and why each change is allowed under the 298B rules.

## Diagnosis

Evidence comes from validation scenes (seeds 125-129), never from the matched scenes 0-2.

| Finding | Evidence | Fix |
|---|---|---|
| v1 trained off-domain, no gripper state, one pooled vector per frame, open loop with no stop | 0/504; final IoU 0.407 vs 0.366 for doing nothing | v2 base: grid expert data, dead-reckoned grippers, landmark tokens, re-planning, done head, landmark-pointer targets (24% unperturbed) |
| Grasp and release points are accurate | When the policy follows the expert's order, grasp and release land within ~1 cm of the expert's | (none needed) |
| It does not know when it is done | 14-20 grip events where the expert needs 4-6; a towel fold finished at 3.1 cm error at step 21 was wrecked by 175 more steps of re-grasping (IoU 0.34) | Progress counter, stronger done signal |
| It cuts the fold arc | Per-step labels repeat each arc waypoint with timing the policy cannot see; the policy lowers the flap early (z 5 cm vs the expert's 10 cm) and lands ~3 cm off | Distinct-waypoint labels, pursued until reached |
| It read simulator truth for hidden landmarks | `Obs` carries true xyz for hidden landmarks; under `landmark_occlusion` v2 effectively saw through the occlusion | Landmark memory (last seen position) |
| Re-planning every step is worse, not better | `execute=1`: 10% vs 37% on validation L0/L1 | Keep 4-step chunks |

## What changed

All in [`scripts/Model_1/`](../../scripts/Model_1/).

| Change | Where | Default |
|---|---|---|
| In-domain expert episodes with waypoint labels, seeds 100-189 (2,520 episodes) | `grid_data.py` | |
| Landmark memory: hidden landmarks keep their last visible position | `act_v2.py` `seen_landmarks`, `ModelOneV2._observe` | on |
| Progress counter: completed grasp-release cycles per hand | `act_v2.py` `release_counts`, `proprio` | on |
| Done signal: loss weight 1.0 and 8 extra copies of each final state | `act_v2.py` `--done-weight`, `--final-repeat` | on |
| Distinct-waypoint labels, pursued until reached (the expert's own controller) | `act_v2.py` `distinct_waypoints`, `_act_distinct` | `--labels distinct` |
| Temporal ensembling (ACT) | `act_v2.py` `--ensemble` at evaluation | off |
| Corrective takeover data (DAgger-style) | `takeover.py` | separate data folder |
| Demo hand events from `Demo.hands` | `act_v2.py` `hand_tokens`, `--use-hands` | **off**: separate variant |
| Paired comparison with DITTO (exact McNemar, scene bootstrap) | `compare_ditto.py` | |

## Why each change is allowed

The 298B plan: *a model may update its estimate of cloth state, retry or replan within a
trial; it may not train, fit an adapter, look up a program by procedure name, retrieve
another example or remember an earlier test attempt; reset between trials.*

- **Landmark memory, progress counter, gripper dead-reckoning:** state kept within one
  trial and reset by `ModelOneV2.reset`. No weights change.
- **Takeover data:** collected offline on development procedures and training seeds
  (130-139; validation 125-129 and the evaluation scenes and demos are refused in code).
  Simulator truth (true landmark positions, the success rule) is used only to choose and
  filter training data, never by the policy. The rollouts include the harness's
  disturbance types; that is robustness training on separate seeds, and it is disclosed
  because DITTO is not trained at all.
- **`Demo.hands`:** the schema allows it (`Demo` is the only information about the test
  procedure, and `hands` is part of it), and DITTO reads exactly these tracks. It changes
  Model 1's story from "learns from demo frames" to "learns from demo frames and hand
  tracks", so it is reported as its own row, never folded into the default.

## Protocol

- Model selection on validation seeds 125-129 only (`evaluate_v2.py --seeds 125 ... 129`).
- The final number is reported once, on the matched scenes 0-2 (84 scenes x 6 conditions =
  504 trials), with the same demos, targets, scorer and disturbances as DITTO's run.
- Paired statistics against DITTO with `compare_ditto.py`, plus the wrong-demo and
  no-demo ablations, so a gain cannot come from ignoring the demonstration.

## Reproduce

```bash
export PYTHONPATH=scripts
python scripts/Model_1/grid_data.py --out data/interim/m1_grid_wp --seeds 100-189
python scripts/Model_1/act_v2.py --data data/interim/m1_grid_wp --out runs/m1_v2/v3 \
    --action-mode pointer --d-model 128 --layers 3 --epochs 15
python scripts/Model_1/takeover.py --checkpoint runs/m1_v2/v3/best.pt \
    --out data/interim/m1_takeover_v3 --seeds 130-139
python scripts/Model_1/act_v2.py --data data/interim/m1_grid_wp data/interim/m1_takeover_v3 \
    --out runs/m1_v2/v4 --action-mode pointer --d-model 128 --layers 3 --epochs 15
python scripts/Model_1/evaluate_v2.py --checkpoint runs/m1_v2/v4/best.pt \
    --out runs/m1_v2/v4/val --seeds 125 126 127 128 129          # selection
python scripts/Model_1/evaluate_v2.py --checkpoint <chosen>/best.pt --out <chosen>/matched \
    --perturb --variants correct wrong none                      # report, once
python scripts/Model_1/compare_ditto.py --v2 <chosen>/matched/correct.csv \
    --ditto <ditto run>/results.csv --out <chosen>/matched/vs_ditto.md
```

## Results

### Selection, validation seeds 125-129 (not the reported number)

DITTO was run through the same harness on the same validation scenes
(`evaluate_v2.py --checkpoint ditto`), so every row is a paired comparison. 140 scenes per
condition; one run's 95% interval is about +/-9 points unperturbed and +/-5 points combined.

| Model | Unperturbed | Disturbed (700) | Combined (840) | vs DITTO, combined |
|---|---|---|---|---|
| DITTO | 40.7% | 23.9% | 26.7% | |
| v2 base (`ptr_d128`, L0/L1 only) | 37% of 70 | | | |
| v3: memory + progress + done signal | **43.6%** | 22.9% | **26.3%** | -0.4 [-5.1, +4.5], p = 0.89 |
| v3h: + `Demo.hands` events | 43.6% | | | |
| v3w: distinct waypoints, re-plan every step | 40.0% | | | |
| v4: + takeover data | 39.3% | 22.0% | 24.9% | -1.8 [-6.9, +3.3] |
| v4h: + takeover + hands | 33.6% | 23.1% | 24.9% | -1.8 [-6.8, +3.3] |
| v6: v3 + occlusion augmentation | 42.9% | **24.7%** | **27.7%** | +1.1 [-3.6, +6.1], p = 0.58 |

What the selection runs showed:

- v3 closes the gap. The base v2 was 25 points behind DITTO on the matched scenes
  (p = 0.0008); v3 is level on validation. It is ahead on the harder levels (L2 +26 points,
  p = 0.01; L3 +17) and after `cloth_displacement` (+7, p = 0.01), behind on L0 (-23) and
  `landmark_occlusion` (-11, p = 0.03). DITTO plans once at step 0, so a landmark hidden at
  step 10 cannot affect it; v3 re-plans and had never seen a visible landmark disappear.
  Occlusion augmentation (`--occlude-aug`) targets that.
- Re-grasp loops are gone: v3's action counts match the expert's. Most remaining failures
  are folds that land 3-8 cm off (the limit is 3 cm).
- Distinct-waypoint labels need per-step re-planning (2/20 -> 11/20 on a slice when
  re-planning every step instead of every 4) and even then are not better than step labels.
- Takeover data (352 corrected episodes) did not help: -1.4 points combined against v3 and
  lower unperturbed. Dropped from the final recipe.
- Occlusion augmentation (v6) halves the occlusion gap (35.7% vs DITTO's 40.7%, was 29.3%)
  and keeps the lead after `cloth_displacement` (+9.3 points, p = 0.002). Against v3 it is
  +1.4 points combined [-2.1, +5.0], p = 0.40: a direction, not proof. Both v3 and v6 are
  trained at the final size on Colab (3 seeds each); the recipe is chosen on validation by
  its three-seed mean, then reported once on the matched scenes.
- `Demo.hands` events change where the model wins (better L0/L1 and napkin, worse towel) but
  not how often. Not used in the final recipe, so the default story stays "learns from demo
  frames".

### Final size (Colab), validation seeds 125-129: choosing the recipe

256-wide, 4 layers, 30 epochs, 3 training seeds per recipe, 840 validation trials each.

| Recipe | Combined, per seed | Mean | Unperturbed mean | Occlusion mean |
|---|---|---|---|---|
| DITTO | | 26.7% | 40.7% | 40.7% |
| v3 | 27.0 / 28.5 / 26.1 | 27.2% | 42.4% | 38.1% |
| **v6** (v3 + occlusion augmentation) | 31.2 / 26.4 / 25.5 | **27.7%** | 42.1% | 40.2% |

v6 was chosen by its three-seed mean, as fixed before the run. The 0.5-point margin over v3
is noise; seed-to-seed spread (about 6 points) is larger than any recipe effect found.

### Reported: matched scenes 0-2, run once

v6, three training seeds, each 504 trials paired with DITTO's matched run
(`runs/m1_v2/final/v6_seed*/matched/vs_ditto.md`).

| | v6 seed 0 | v6 seed 1 | v6 seed 2 | v6 mean | DITTO |
|---|---|---|---|---|---|
| No disturbance (84) | 41.7% | 38.1% | 41.7% | 40.5% | 48.8% |
| Scheduled disturbances (420) | 26.2% | 21.7% | 24.8% | 24.2% | 28.3% |
| Combined (504) | 28.8% | 24.4% | 27.6% | **26.9%** | **31.7%** |
| Difference, combined [95% CI] | -3.0 [-10.3, +4.4] | -7.3 [-14.9, +0.0] | -4.2 [-10.1, +1.6] | -4.8 | |
| McNemar p | 0.24 | 0.003 | 0.069 | | |

**Model 1 v2 does not beat DITTO on the matched scenes.** It is 4.8 points behind on average
(one seed significantly, two not). Against v1 (0/504) and the v2 base (25 points behind
unperturbed, p = 0.0008), the gap is much smaller, but it is still a gap.

Where it stands against DITTO (mean of three seeds, matched scenes):

| Better than DITTO | Level | Worse than DITTO |
|---|---|---|
| L2 unperturbed 38% vs 19% | napkin, sleeves_in, tshirt_basic, towel_quarters | L0/L1 unperturbed: 49% / 43% vs 71% / 76% |
| `cloth_displacement` 9% vs 4% | L3 unperturbed 32% vs 29% | `partial_fold_reversal` 25% vs 43% |
| `fabric_bunching` 43% vs 38% | | `landmark_occlusion` 40% vs 49% |
| towel_half 50% vs 42% | | pants 27% vs 50%; longsleeve 3% vs 15% |

The model does use the demonstration: with the wrong procedure's demo it succeeds 0/48 for
every seed, and with no demo 5-11% (correct demo 38-42%).

The matched scenes were kinder to DITTO than validation was (31.7% vs 26.7% combined;
L1 76% vs 63%; pants 50% vs 25%), and the 84 matched scenes are fewer than the 140
validation scenes. That is why validation (parity) and the matched run (-4.8) differ;
it is reported as measured, not adjusted.

What would most likely close the remaining gap, from the failures: precision on L0/L1
(DITTO's rigid replay is exact when the scene matches the demo; Model 1's folds land
3-8 cm off), and recovery after `partial_fold_reversal`, which DITTO handles by finishing
its replay and Model 1 handles by re-planning from a state it rarely saw in training.

### After the matched run: v7, the aligned demo path as pointer targets (validation only, Dec 15 2026)

Why: on validation, DITTO and v6 fail on different scenes. DITTO wins L0/L1 (its rigid
replay is exact when the live garment is a moved copy of the demo); v6 wins L2/L3. v7
(`plan_prior.py`, `act_v2.py --use-plan`) gives the policy DITTO's aligned demo path: its
48 key points (every grasp and release, and the turns between them) become extra pointer
targets, with the alignment's fit error as a feature, so the policy can learn when to
follow the path. v7s adds plan-shift augmentation (20% of samples see the plan 2-6 cm off
the cloth). v7 reads `Demo.hands` and reuses DITTO's alignment step; it was never run on
the matched scenes.

Final size on Colab (256-wide, 4 layers, 30 epochs, 3 seeds each), validation seeds 125-129,
840 trials per checkpoint, paired with DITTO:

| Recipe | Combined, per seed | Mean | Unperturbed | L0 / L1 | L2 / L3 |
|---|---|---|---|---|---|
| DITTO | | 26.7% | 40.7% | 46% / 40% | 10% / 11% |
| v6 | 31.2 / 26.4 / 25.5 | **27.7%** | 42.1% | 29% / 32% | 26% / 24% |
| v7 | 27.3 / 29.5 / 23.0 | 26.6% | 38.8% | 28% / 30% | 25% / 24% |
| v7s | 30.5 / 26.5 / 23.1 | 26.7% | 37.1% | 28% / 32% | 25% / 22% |

v7 does not help. It imitates the expert about twice as precisely (validation L1 0.021 vs
0.039), lands grasps and releases within 1 mm of the plan, and stays within about 5 mm of
DITTO's path, yet L0 does not move (28% vs DITTO 46%). The success rule counts every
landmark visible at the end; a placement 2-3 mm off lets a folded-under landmark show and
fails the 3 cm check. DITTO replays a complete fold that already worked on an identical
garment, so at L0/L1 it lands exactly. Decoding changes chosen on validation did not help
either (v7 seed 0 or v7s seed 0, 140 unperturbed scenes): targeting the chosen plan point
exactly 34.3% vs 42.1%, re-planning every step 43.6% vs 42.1%, stop threshold 0.3 identical.

### v8: a learned follow-the-demo switch (validation Dec 22 2026, then the second matched run)

Why: v7 showed that pointing at the aligned plan is not enough. At L0/L1 only DITTO's full
replay lands exactly. v8 (`act_v2.py --follow`, on top of v7s) adds one output, a "follow"
logit, and turns it into a switch:

- **Training label.** A training pair (live episode, demo episode) is labelled *follow* when at
  least 90% of the expert's targets are key points of the aligned demo plan, within 2 mm (an
  idle hand agrees). This holds for 74% of L0 pairs, 72% of L1 and none of L2/L3.
  Plan-shifted samples (the v7s augmentation) are labelled *don't follow*.
- **At test time.** If p(follow) >= 0.5 the hands are driven by DITTO's own executor on the
  same aligned plan; a test checks the actions are identical to DITTO's. Otherwise v8's own
  policy acts. With `--gate replan` (chosen) the switch is re-checked every 4 steps, and
  once it lets go it never takes the replay back; `--gate once` decides at the first step.
- **Disclosure.** v8 reads `Demo.hands`, reuses DITTO's alignment and runs DITTO's replay as
  one of its actions. The claim is "Model 1 learns when to replay the demonstration and when
  to act on its own", not "learning instead of retargeting".

Final size on Colab (256-wide, 4 layers, 30 epochs, 3 seeds, about 67 min each on a T4).
Held-out follow accuracy on training data 98.4-98.6%.

**Validation seeds 125-129** (840 trials per checkpoint, paired with DITTO;
`runs/m1_v2/final/v8_seed*/val_{replan,once}/`):

| Recipe | Combined, per seed | Mean | Unperturbed | L0 / L1 | L2 / L3 |
|---|---|---|---|---|---|
| DITTO | | 26.7% | 40.7% | 46% / 40% | 10% / 11% |
| v6 | 31.2 / 26.4 / 25.5 | 27.7% | 42.1% | 29% / 32% | 26% / 24% |
| v8, gate replan | 34.3 / 33.0 / 29.9 | **32.4%** | 48.1% | 40% / 41% | 23% / 25% |
| v8, gate once | 34.4 / 32.6 / 29.9 | 32.3% | 48.3% | 41% / 39% | 23% / 25% |

Per seed against DITTO (replan): +7.6 (McNemar p 5e-7), +6.3 (p 6e-5), +3.2 (p 0.02; the
scene-bootstrap CI [-1.1, +7.5] includes zero). Replan was chosen over once (a 0.1-point tie)
because it is the default and does better after `cloth_displacement` (8.6% vs 6.0%).

**Matched scenes 0-2: the second use of these scenes.** The first was v6 on Dec 10. v8 and
its gate were fixed on validation before this run, and nothing was changed after it.
504 trials per seed, paired with DITTO's matched run (`runs/m1_v2/final/v8_seed*/matched/`):

| | v8 seed 0 | v8 seed 1 | v8 seed 2 | v8 mean | DITTO | v6 mean |
|---|---|---|---|---|---|---|
| No disturbance (84) | 51.2% | 44.0% | 54.8% | 50.0% | 48.8% | 40.5% |
| Scheduled disturbances (420) | 28.6% | 29.5% | 27.6% | 28.6% | 28.3% | 24.2% |
| Combined (504) | 32.3% | 31.9% | 32.1% | **32.1%** | **31.7%** | 26.9% |
| Difference, combined [95% CI] | +0.6 [-6.2, +6.9] | +0.2 [-6.3, +6.2] | +0.4 [-5.6, +6.0] | +0.4 | | -4.8 |
| McNemar p | 0.84 | 1.0 | 0.92 | | | |

**On the matched scenes v8 ties DITTO (+0.4 points, no seed significant).** It closes
v6's 4.8-point gap but does not beat DITTO. On validation it is 5.7 points ahead. As with
v6, the matched scenes favour DITTO more than validation does (DITTO L1 unperturbed 76%
matched vs 63% validation), and they are fewer (84 scenes vs 140).

Where it stands against DITTO on the matched scenes (mean of three seeds):

| Condition | v8 | DITTO |
|---|---|---|
| L0 / L1 unperturbed | 65% / 62% | 71% / 76% |
| L2 / L3 unperturbed | 29% / 44% | 19% / 29% |
| `fabric_bunching` | 43% | 38% |
| `cloth_displacement` | 6% | 4% |
| `landmark_occlusion` | 49% | 49% |
| `partial_fold_reversal` | 41% | 43% |
| `grasp_slip` | 5% | 8% |

Ablations, matched scenes, unperturbed (`runs/m1_v2/final/v8_seed*/ablation/`):

| Variant | Per seed | Mean | L0 / L1 | L2 / L3 |
|---|---|---|---|---|
| correct demo | 51.2 / 44.0 / 54.8 | 50.0% | 65% / 62% | 29% / 44% |
| switch off (`nofollow`: plan kept, replay off) | 47.6 / 35.7 / 46.4 | 43.3% | 56% / 44% | 29% / 44% |
| wrong procedure's demo | 0 / 0 / 0 (48 each) | 0% | | |
| no demo | 0 / 0 / 0 | 0% | | |

The switch adds 6.7 points, all of it at L0/L1, where it replays; at L2/L3 it lets go and
the results are identical with and without it. v8 depends on the demonstration more than
v6 did: 0% without one (v6: 5-11%).

Baseline check: DITTO re-run through `evaluate_v2.py --checkpoint ditto` on the 84
undisturbed matched scenes reproduces the team's DITTO file (`m1_ditto_results`) exactly in
success and action count. IoU differs in the last digits, so the simulator is not
bit-for-bit deterministic, but no outcome changed.

What is left: L0/L1. Even with the switch, v8 is behind DITTO there on the matched scenes.
The likely cause is the switch letting go on scenes the replay would have finished, which
has not been checked yet. Any further tuning has to be chosen on validation, and a new
reported number needs held-out scenes that have not been used yet; scenes 0-2 have now been
used twice.
