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
