# Self-improving agents: what ZUPA can actually use

**Owner:** Zoheb (Model 3) · **Written:** 6 Dec 2026 · **Status:** proposal for 298B, nothing here is built yet

The professor raised self-improving agents in class. This note goes through the
sources we looked at and keeps only what helps ZUPA under our own rules. Most of
what these systems do is not allowed in our experiment, and this note says so.

## Bottom line

1. **Our rules leave room for self-improvement in two places only.**
   - **Inside one trial:** re-observe, retry or replan.
   - **Offline on development data:** before the freeze.

   Test-time training, cross-trial memory and example retrieval are all ruled out (see the rules below).
2. **The within-trial part is already in the plan.** It is Model 3's verifier (`continue` / `re-observe` / `retry` / `stop`) with a verifier-on/off ablation. The papers do not give us a new model. They tell us how to build that verifier and how to evaluate it so a reviewer believes the result.
3. **One offline addition is worth doing:** a harness-refinement loop on development procedures, in the style of SEAR and RoboRSI. Its output is frozen and hashed before test.
4. **One more is optional:** self-generated DSL labels for the LoRA, in the style of RoboCat. They must be tagged and reported separately.
5. **The rest does not fit:** test-time fine-tuning, persistent memory across tasks, live frontier-model control, and hardware redesign.
6. **We are not ready for any of it yet.** The current Model 3 policy is open loop, and the success rule is below the 90% agreement bar. See [Blockers](#blockers).

## The rules we have to respect

From the [298B semester plan](../original_understanding/Astra/298B_SEMESTER_PLAN.md), section 1:

> A model may update its estimate of cloth state, retry or replan within a trial.
> It may not train, fit an adapter, look up a program by procedure name, retrieve
> another example or remember an earlier test attempt. Reset between trials.

The same plan puts "the proposal's persistent-memory hybrid" outside the core
spring work. [`ZeroUpdatePolicy`](../../scripts/interfaces/base.py) enforces the
no-weight-update part in code.

| Self-improvement mechanism | Allowed at test time? | Allowed offline on dev data? |
|---|---|---|
| Re-observe / retry / replan within one trial | **Yes** | n/a |
| Refine prompts, skill code, verifier thresholds | No (that would be learning between test trials) | **Yes**, frozen before test |
| Library of past programs or examples, retrieved per task | **No** ("retrieve another example") | Only as frozen general skills, never keyed by procedure |
| Memory of earlier attempts (lessons, reflections) | **No** ("remember an earlier test attempt") | Yes, if folded into the frozen harness |
| Fine-tune weights on own rollouts | **No** | Yes, as part of offline LoRA training |
| Verifier reads the evaluator's target / `success()` | **No** (privileged) | Dev judging only |

## What each source gives us

| Source | Verdict | What we take |
|---|---|---|
| **SEAR** (Wang, Li et al., 2026) | **Most useful** | Evaluation controls; the offline harness-refinement loop; "share skills, not task-specific solutions" |
| **SenseNova-RoboRSI-27B** (2026) | Idea yes, model no | "Weights frozen, keep only harness changes that pass a retest." That is the same lesson as SEAR. |
| **RoboCat** (Bousmalis et al., 2023) | Offline only, optional | Self-generated, filtered training data for the M3 LoRA |
| **FabricFolding** (He et al., 2023) | Useful for the verifier | Precondition gate (coverage + required keypoints visible before folding) |
| **Lee et al., 2020** | Small | A warning: 2D overlap misjudges multi-layer folds. Their stated open problem (detecting success or an unrecoverable state) is exactly our verifier's job. |
| AWS agent-orchestrated platform | **No** | Continuous fine-tune-and-deploy is test-time weight updating, which the rules forbid |
| HardwareRSI | **No** | Redesigns physical hardware. We have no hardware loop. |

### SEAR

Wang, Li, et al., *SEAR: Self-Evolving Agentic Robotics*, arXiv:2610.18792, Oct
2026. Code: <https://github.com/Self-Evolving-Agentic-Robotics/SEAR>.

**Summary.** A language-model agent writes a robot control program, runs it,
reads what went wrong and revises it. It keeps a *library* of code skills and
written lessons between tasks. A sealed judge grades the frozen policy on initial
states the agent never saw. The study covers 330 simulated tasks, 5 physical
tasks and 7 language models.

**Take:**
- **Table 2, the five ways a self-improving agent looks better than it is**,
  each with a control: more attempts, familiar tasks, privileged information,
  luck, a bigger budget. This is the most valuable thing in any of these sources
  for us. It is how we make a verifier-on/off result defensible. See
  [Evaluation](#how-to-evaluate-it).
- **What transfers:** grasp and control routines carried across tasks and
  simulators; task-specific solutions did not. This matches our plan's ban on
  handcrafted per-procedure programs. Refine the four shared skills and the
  verifier, never per-procedure code.
- **The offline loop:** propose a change, test it on development seeds, keep it
  only if validation improves.

**Don't take:**
- **Their library carried across test tasks ("Lineage").** It is exactly
  "remember an earlier test attempt".
- **Auto-research.** It fine-tunes a VLA on collected rollouts, which is a weight
  update.
- **Agent-as-policy with a frontier model in the control loop.** On hardware it
  took a median 12.8 min per episode against 3.8 for a frozen code policy. We
  also committed to a Qwen-class model.

**Read critically:**
- **No cloth at all.** Every task uses rigid objects with a primitive API and a
  success predicate.
- **Libraries can hurt.** On RoboLab, GPT-5.6-sol scored 46.9% with no library
  and 42.4% with its own library; only another model's library raised it, to
  60.6%. A library is not automatically a win.
- **Gains depend on difficulty.** The library mattered most when the model
  already succeeded some of the time. If Model 3 almost never folds correctly,
  refinement will not save it.

### SenseNova-RoboRSI-27B

Model card: <https://huggingface.co/sensenova/SenseNova-RoboRSI-27B>. Repo:
<https://github.com/OpenSenseNova/SenseNova-RoboRSI>. Apache-2.0, released
2026-11-23.

**Summary.** A 27B vision-language model fine-tuned from Qwen3.8-27B. It writes
code for gripper target poses, calls a VLA for motion, and reviews trajectories.
"RSI" alternates two stages:
1. Harness optimisation with frozen weights, keeping only changes that pass a
   retest.
2. Offline fine-tuning on filtered rollouts.

**Take:** the same frozen-weights, retest-before-keeping rule as SEAR. Nothing
new beyond that.

**Don't take the model:**
- The card's example uses 4 GPUs in BF16, about 54 GB of weights. That is more
  than a Colab T4 or our single RTX 4090.
- There is no technical report yet.
- Physical results are 10 trials per arm.
- The README leaderboard numbers don't say which checkpoint they belong to.
- Cloth appears only in one figure caption; there are no folding results.

The 9B variant (listed for 4 Dec 2026) could at most be tested as a zero-shot
emitter, as one row in an ablation. That is not self-improvement.

### RoboCat

Bousmalis et al., *RoboCat: A Self-Improving Generalist Agent for Robotic
Manipulation*, arXiv:2306.11706, 2023. Not re-read in full for this note; check
it before citing details.

**Summary.** Fine-tune on a few demos, practise the task, filter the
self-generated data, add it to training, retrain.

**Our version (offline, development procedures only):**
1. Model 3 emits DSL programs for development clips that lack audited labels.
2. Keep only programs that parse, execute in SoftGym, and pass the dev judge.
3. Add them to LoRA training with `source = self_generated`.

**Risks:**
- The 298B plan asks for *audited* video-to-DSL targets. Self-labels are not
  audited.
- The dev judge is the unvalidated success rule (see below), so the kept labels
  carry its errors.

Report LoRA with and without self-labels. Do this only if the audited set stays
far short of the ~200 segments the plan aims for.

### FabricFolding

He, Meng, Sun, Wang, Meng, *FabricFolding: Learning Efficient Fabric Folding
without Expert Demonstrations*, arXiv:2303.06587, *Robotica*. Long-sleeve
T-shirt: 0.822 coverage, 0.88 fold success. Towel: 0.958, 0.92.

**Not self-improving.** The folding routine is hand-written.

**Take for the verifier:**
- **Precondition gate.** Start folding only when coverage passes a threshold
  *and* the needed keypoints are detected; otherwise keep smoothing. This is a
  ready-made rule for our `fold` precondition.
- **Keypoints as landmarks.** Their keypoint detector, trained on 1,809 real
  images, is the route to grounding our landmarks from real images in 298B. That
  is perception work, not self-improvement.

**Don't take:**
- Adding pick & drag as a fifth skill. It changes the DSL. Revisit only if
  tucked sleeves show up as a common failure.

### Lee et al., 2020

Lee, Ward, Cosgun, Dasagi, Corke, Leitner, *Learning Arbitrary-Goal Fabric
Folding with One Hour of Real Robot Experience*, arXiv:2010.03209.

**Summary.** One-shot offline batch RL with a goal-image target, then a frozen
policy. No improvement loop. Multi-layer folds reached 6/10 and 1/10.

**Two useful points:**
- 2D overlap (IoU) misjudges folds where the cloth covers itself. Our verifier
  must not decide "fold done" from mask overlap alone.
- Their future work names "detect a successful final state, or whether the
  configuration is unable to be recovered from" as unsolved. That is the
  verifier's `stop` decision.

Hindsight relabelling could help Model 4's dynamics data, but that is
Sujith's area.

## Proposal

### 1. Within-trial verifier for Model 3 (test time, allowed)

**Where the code is now.**
[`HierarchicalDSLPolicy.act`](../../scripts/Model_3/policy.py) is open loop:
- It tracks its own end-effector position by adding up commanded steps
  (`self._ee_pos`).
- It decides "reached" from that estimate, not from an observation.
- When a target cannot be grounded it **skips the subgoal** and moves on.

Nothing ever checks whether a grasp held or a fold landed.

**Design.** Every check reads only the policy's own `Obs`:
- garment mask;
- landmarks with `visible` and `confidence`;
- a snapshot of landmark positions taken when the subgoal started.

The checks per operation:

| Op | Precondition (else `re-observe`, then `smooth`) | Postcondition (else `retry`) |
|---|---|---|
| `grasp(l)` | `l` visible, confidence ≥ c | after a small lift, `l` moved with the commanded motion (within r) |
| `fold(src→dst)` | coverage ≥ S before the first fold; `src` and `dst` visible (FabricFolding gate) | `src` within ε of the `dst` position recorded at subgoal start; mask area shrank in the fold direction. Never IoU alone (Lee et al.) |
| `smooth` | — | coverage increased by ≥ δ, or hit the cap |
| `release` | — | grasped landmark stays put after opening |

**Decision rule:**
- `continue` if the postcondition holds.
- `re-observe` (wait k steps) if a needed landmark is hidden.
- `retry` the op if it fails, at most R times per op.
- `stop` (abstain) when retries are exhausted or the cloth state is unrecoverable
  (coverage collapsed, landmarks lost).

**Hard budget.** The same maximum action count with the verifier on and off.

**The verifier must never use:**
- `eval.metrics.success`;
- a `FoldTemplate`;
- the evaluator's goal;
- simulator truth for hidden landmarks.

Add a unit test that fails if anything under `scripts/Model_3/` imports
`eval` or `FoldTemplate`. This is SEAR's "privileged information" control
enforced in code.

**Log per trial:**
- `replan_count` (the hook already exists on `ZeroUpdatePolicy`);
- retries per op;
- failure stage;
- false accept and abstention counts.

These map onto the `fact_trials` columns in the plan.

### 2. Offline harness refinement (development data only)

The loop, run by us or a coding agent:
1. Propose one change. Candidates: skill parameters, verifier thresholds
   (c, r, ε, S, δ, R, k), or the emitter prompt.
2. Run it on development procedures with DEV seeds.
3. Accept it only if it improves on held-apart VAL seeds.
4. Log every change.

At the freeze, hash the harness the same way as weights (`pre/post_weight_sha256`)
so "the harness did not change during test" is checkable.

**Rules:**
- Shared skills and verifier only. No per-procedure branches; the plan forbids
  handcrafted per-procedure programs.
- **Do not optimise against `success()` alone.** It agreed with human labels on
  15/23 decided cases (absolute rule) and 19/28 (pose-aligned). Both are below
  the plan's 90% bar. A loop tuned against a 65–68% judge learns the judge's
  mistakes. Judge on human-labelled dev episodes plus ordered fold milestones
  until a scorer passes.

### 3. Optional: self-generated DSL labels

As in the RoboCat section: dev procedures only, tagged, reported with and without.

## How to evaluate it

SEAR's Table 2, mapped to our verifier-on/off ablation (25 alternate trials in
the budgeted study):

| Looks like improvement because… | Our control |
|---|---|
| More attempts | Verifier on and off get the **same maximum action budget**; report retries actually used |
| Familiar tasks | Harness refinement sees only DEV/VAL seeds of development procedures; L3 withheld procedures only after the freeze |
| Privileged information | Verifier reads only `Obs`; import-guard test; code review before freeze |
| Luck | Paired matched cases with 95% intervals (already in the plan); report per procedure |
| Bigger budget | Log steps, wall time and GPU time per condition |

Report the ablation even if the verifier does not help. A verifier that only
converts silent failures into abstentions is still a finding (false-accept rate
goes down), but it is not a success-rate gain and should not be described as one.

## What we are not doing

- Test-time fine-tuning or adapters (AWS-style loop, RoboRSI fine-tune stage, SEAR auto-research).
- Any memory or library that persists across test trials (SEAR "Lineage", Voyager/ExpeL-style retrieval).
- Frontier API models acting live in the loop.
- Hardware redesign (HardwareRSI).
- Swapping in the 27B RoboRSI model.

## Blockers

These have to be fixed before any of the above can produce a number:

1. **The Model 3 emitter has no vision input.** `VLMSubgoalEmitter` is not wired to demo frames (298B plan, Zoheb's lane).
2. **Model 3 LoRA data loading is broken on main.** `Model_3.vlm_dataset.build_examples` calls `load_dsl_pairs(split)` without `prod_dir`, which raises `FileNotFoundError` (checked on `origin/main` at `a0fb9fb`).
3. **The success rule is not validated.** Agreement is below 90%. Round 3 labelling is deferred, and the two-hand long-sleeve expert fold leaves a crumpled target ([`success_rule.py`](../../scripts/eval/success_rule.py) docstring).
4. **`Obs` has no end-effector pose or gripper state.** The grasp postcondition must be inferred from landmark motion, or the schema needs a proprioception field. That is a team decision, since every condition uses `Obs`.

## Sources and how well each was checked

| Source | Checked |
|---|---|
| SEAR, arXiv:2610.18792 | PDF read (first 6 pages plus a full-text search) |
| FabricFolding, arXiv:2303.06587 | PDF read (method and results) |
| Lee et al., arXiv:2010.03209 | PDF read (method and results) |
| SenseNova-RoboRSI-27B | Model card and GitHub README via a web summary; no paper exists; the 9B and GGUF pages not opened |
| RoboCat, arXiv:2306.11706 | From memory of the paper; not re-read |
| AWS platform, HardwareRSI | Only the pasted summary; no primary source found. Do not cite without one. |
