% ZUPA — Workbook 1
% Team 4 · Akotiya · Dugyala · Lad · Verma · Waghu · DATA 298A · San José State University
% 7 October 2026

# 1.1 Project Background and Executive Summary

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Vidushi Verma (§1.1) · draft assembled by Zoheb Waghu · 7 October 2026

---

## 1.1.1 Background, need, problem, motivation, and goals

**Background and need.** Robots can be pretrained on broad manipulation skills, yet they still fail
to acquire a *new* physical procedure from a single human demonstration. The need is acute for
**garments**: cloth is deformable, has no stable 6-DoF pose, and admits many valid folding
trajectories, so a procedure cannot be reproduced by copying a recorded trajectory.

**Target problem.** Given **one** human video of a folding procedure the robot has never seen, and
with model weights **frozen at test time** (no gradient update, no fine-tuning, no adapter fit), the
robot must perform that procedure. This is *zero-update procedure acquisition*.

**Motivation.** Because cloth admits no canonical pose, folding is not merely a hard task — it is a
*fair* test of one-shot procedural imitation: no method can pass by pose-conditioned trajectory
replay. The testbed therefore isolates the real question rather than rewarding a shortcut.

**Goals.** (1) Determine which **policy representation** most reliably transfers a single
demonstration into a successful fold under identical data, embodiment, sensors, action limits, and
evaluation. (2) Hold every fairness control constant so that **architecture is the only free
variable**. (3) Characterise where each representation succeeds and fails across a graded
generalisation ladder (L0–L3) and under execution perturbations.

## 1.1.2 Approach and methods

ZUPA is a **controlled comparison**. Five policy representations are implemented and run through one
shared observation/action contract and one evaluation harness:

- **Baseline — DITTO**: object-motion trajectory transfer (the published reference, not one of the
  four models).
- **Model 1 — Demo-conditioned ACT/VLA** (the only model required to *finish* in 298A).
- **Model 2 — Diffusion policy** reusing Model 1's encoder verbatim.
- **Model 3 — Hierarchical VLM → DSL subgoals → skills** (Qwen2.5-VL + LoRA).
- **Model 4 — Cloth world model + MPC** with discrepancy-triggered recovery.

The single-demonstration rule is enforced in code (loaders raise on a held-out procedure in a
training split). The project follows a CRISP-DM-based lifecycle with an added environment/interface
construction stage, two phase gates, and an evaluation harness built *before* the models so results
cannot be tuned against the test set. Data comes from a self-collected benchmark (FoldDemo-60) plus
open datasets (Flat'n'Fold, VR-Folding, BiFold) and ~2,500 SoftGym/SO-101 episodes; evaluation uses
the L0–L3 ladder with matched trials.

## 1.1.3 Expected contributions and applications

**Contributions.** (1) The first controlled, matched, **zero-update** comparison of five policy
representations for one-shot garment folding, where architecture is the only free variable.
(2) Quantitative garment task-success numbers for DITTO, which the original paper does not report.
(3) An explicit, verifiable **subgoal DSL** bridging a vision-language model to a small skill library.
(4) A reusable evaluation harness and data contract for deformable-object procedural imitation.

**Applications.** Methods that acquire a procedure from a single human video without retraining
generalise beyond folding — to assistive and domestic manipulation of deformable objects (laundry,
packaging, cable and textile handling) and to any setting where collecting task-specific training data
for every new procedure is impractical.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 1.2 Project Requirements

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Vidushi Verma · Draft 4 October 2026

Every requirement below carries an identifier, a measurable acceptance threshold, the method
used to verify it, and the component it traces to. Requirements marked ⚑ carry thresholds the
team has not yet ratified — confirm these before submission.

---

## 1.2.1 Functional requirements

What the system does, independent of how well any model performs.

| ID | Requirement | Acceptance criterion | Verification | Traces to |
|---|---|---|---|---|
| **FR-1** | The system shall accept exactly one human demonstration video of a test procedure and produce a robot action sequence for that procedure. | One `Demo` record of `DEMO_FRAMES = 11` sampled frames is accepted; an action sequence is returned. | Harness integration test | `interfaces/schema.py` |
| **FR-2** | The system shall perform **no gradient update, fine-tuning step, or adapter fit** for the test procedure at inference time. | Model parameter checksums are identical before and after `reset(demo)` and after a full rollout. | Automated parameter-hash assertion in the harness | `models/base.ZeroUpdatePolicy` |
| **FR-3** | Data loaders shall refuse any held-out procedure requested for a training or validation split. | `HeldOutLeakError` is raised. | `tests/test_split_guard.py` | `interfaces/loaders.py` |
| **FR-4** | All five methods shall receive an identical input interface: the same `Demo` record and the same `Obs` record. | Byte-identical demo and initial observation across all five conditions for a given key. | Harness equality check across conditions | `eval/harness.py` |
| **FR-5** | Trials shall be reproducible and matched: the tuple *(procedure_id, level, seed)* shall fully determine the initial garment state. | Two runs with the same tuple produce the same initial `Obs`. | Repeat-run comparison | `envs/` |
| **FR-6** | Robot actions shall be bounded by shared limits. | Every emitted `Action` satisfies ‖d_pos‖ ≤ 0.05 m and ‖d_rot‖ ≤ 0.15 rad per step. | Assertion on every harness step | `interfaces/constants.py` |
| **FR-7** | The system shall inject a specified perturbation at a specified timestep during execution. | The five perturbation types fire at `perturbation.at_step` in every condition. | Perturbation unit tests | `eval/perturbations.py` |
| **FR-8** | The system shall detect divergence between predicted and observed cloth state and trigger a recovery action. | A discrepancy above threshold produces a regrasp or correction action. | Model 4 perturbation trials | `models/m4_wm` |
| **FR-9** | Every trial shall emit a complete, persisted record. | `TrialRecord` contains all steps, success outcome, IoU, landmark error, timing, action count and replan count. | Schema validation on write | `eval/harness.py` |
| **FR-10** | Experiments shall be reproducible from version control alone. | Pinned environment, fixed seeds, committed configs, versioned checkpoints, logged trial records. | Clean-machine rebuild | repository |
| **FR-11** ⚑ | A web interface shall allow a user outside the team to upload a demonstration and run a selected method in simulation. | Upload accepted, method selected, rollout returned. | Manual acceptance test | *stretch — 298B* |

---

## 1.2.2 AI-powered requirements

Model behaviour, each with a numeric threshold.

| ID | Requirement | Target | Verification | Traces to |
|---|---|---|---|---|
| **AIR-1** ⚑ | Garment mask segmentation on held-out frames | IoU ≥ 0.85 | Perception evaluation split | `perception/` · Liza |
| **AIR-2** ⚑ | Landmark detection across the 12-name vocabulary | PCK ≥ 0.80 at 0.05 normalised distance | Perception evaluation split | `perception/` · Liza |
| **AIR-3** ⚑ | Contact and fold-stage classification | accuracy ≥ 0.85 | Held-out annotated frames | `perception/` · Liza |
| **AIR-4** | **Baseline reproduction fidelity.** The reproduced DITTO shall match the published relative trajectory pose errors on rigid-object data. | Within stated tolerance of **0.2226 rad** rotation and **0.0387 m** translation (LoFTR without CNOS) | Re-run of DITTO Table II | `models/ditto` · Sujith |
| **AIR-5** ⚑ | **Primary success criterion.** At least one model family shall reach the stated task success at L0 in simulation. | Task success ≥ 80%, final-shape IoU ≥ 0.70 | 10 matched trials per condition | `eval/` |
| **AIR-6** ⚑ | At L3 on the three held-out procedures, the best model shall exceed the reproduced DITTO baseline. | Strictly greater, reported with 95% bootstrap confidence intervals | Matched paired trials | `eval/stats.py` |
| **AIR-7** | **The programmatic success function shall agree with human judgement.** | ≥ 90% agreement on 30 hand-labelled episodes | Manual validation, performed *before* data collection | `eval/metrics.py` |
| **AIR-8** ⚑ | Cloth forward-model prediction error shall be reported and bounded. | 1-step and 5-step mask IoU error curves reported; 1-step IoU ≥ 0.80 | Forward-model held-out evaluation | `models/m4_wm` |
| **AIR-9** ⚑ | The VLM shall emit syntactically valid DSL for a demonstration video. | ≥ 90% of emitted subgoal sequences parse against the frozen grammar | Grammar validator | `models/m3_hier` · Zoheb |
| **AIR-10** ⚑ | Subgoal sequences shall match the reference ordering. | Normalised edit distance ≤ 0.25 against annotated ground truth | DSL comparison | `models/m3_hier` |
| **AIR-11** ⚑ | Diffusion samples shall be feasible. | ≥ 95% of sampled action sequences satisfy FR-6 action limits | Feasibility filter statistics | `models/m2_diffusion` |
| **AIR-12** | Generalisation degradation shall be quantified, not merely observed. | Success rate reported at each of L0–L3 with 95% confidence intervals and paired bootstrap comparisons | `eval/stats.py` | `eval/` |

> **Note on AIR-4.** The DITTO paper reports no quantitative task-success rates — its real-robot
> evaluation is qualitative prose. Table II is therefore the only reproducible published number,
> and our garment task-success figures for DITTO are new.

---

## 1.2.3 Data requirements

| ID | Requirement | Acceptance criterion | Verification |
|---|---|---|---|
| **DR-1** | FoldDemo-60 shall contain 60 consented human folding videos covering 10 procedures, split 7 development and 3 held-out. | 60 records present; `configs/splits.yaml` disjoint and frozen | Manifest count + `tests/test_split_guard.py` |
| **DR-2** | Approximately 2,500 short-horizon robot episodes shall be collected on **development procedures only**. | Episode count ≥ 2,400; zero held-out procedures present | Dataset audit |
| **DR-3** | Every external dataset shall carry a recorded licence, source URL, checksum and acquisition date. | A manifest entry exists per source in `data/manifests/` | Manifest review |
| **DR-4** | **Held-out procedures shall never enter any training or validation split.** | Enforced in code, not by convention | `HeldOutLeakError` (FR-3) |
| **DR-5** | All data reaching a model shall conform to the shared schema. | Every record validates as `Obs`, `Demo` or `Episode` | Schema validation on load |
| **DR-6** | Human video collection shall be consented, and released data shall respect participant consent and source licences. | Signed consent per participant; release filtered accordingly | Consent records |
| **DR-7** | Raw data shall be immutable and separated from processed data. | `data/raw/` write-once and checksummed; derived artefacts in `data/processed/` | Directory policy + checksums |
| **DR-8** | Data volume shall be planned for. | Storage budget documented, including VR-Folding at approximately 80 GB | §2.4 resource plan |

---

## 1.2.4 Requirements not in scope for DATA 298A

Stated explicitly so that scope is unambiguous.

| Item | Status |
|---|---|
| Episodic memory, attempt-1 → attempt-2 improvement | Deliberately excluded from the four model definitions so it does not confound the comparison. Stretch extension only. |
| GarmentLab / Isaac Sim environment | De-scoped from 298A; SoftGym supports every claim. |
| Physical SO-101 hardware trials | Reduced-scope demonstration, contingent on equipment availability. The core comparison completes in simulation. |
| FR-11 web interface | 298B, time permitting. |

---

## 1.2.5 Verification summary

| Category | Count | Verified by |
|---|---|---|
| Functional | 11 | automated tests + harness assertions |
| AI-powered | 12 | held-out evaluation with confidence intervals |
| Data | 8 | manifests, schema validation, split guard |

⚑ **Nine thresholds require team ratification** before submission: AIR-1, 2, 3, 5, 6, 8, 9, 10, 11
and FR-11's scope. These are commitments the team will be assessed against.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 1.3 Project Deliverables

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Vidushi Verma (§1.3) · draft assembled by Zoheb Waghu · 7 October 2026

---

## 1.3.1 Deliverable categories

The project produces four kinds of deliverable: **reports**, **prototypes** (the five policy
representations), **development applications** (shared infrastructure), and **data/released
artifacts**. The core comparison completes in simulation; a physical demonstration is a reduced-scope
deliverable contingent on hardware availability.

| # | Deliverable | Type | Semester | Status |
|---|---|---|---|---|
| D1 | Workbook 1 (requirements, methodology, surveys, plan, schedule) | Report | 298A | In progress |
| D2 | Progress Reports 1–2 | Report | 298A | PR1 submitted |
| D3 | 298A final report + 298B thesis/report | Report | 298A/B | Planned |
| D4 | Abstract + presentation deck | Report | 298A | Draft |
| D5 | Shared data contract (`schema.py`, landmark vocabulary) | Dev application | 298A | In progress |
| D6 | SoftGym environment exposing `Obs`/`Action` | Dev application | 298A | In progress |
| D7 | Evaluation harness + metrics + perturbations (Gate 1) | Dev application | 298A | Planned |
| D8 | Perception stack (masks, landmarks) | Dev application | 298A | In progress |
| D9 | DSL grammar + BiFold parser + skill library | Dev application | 298A | Scaffolded |
| D10 | Baseline — DITTO reproduction (Table II) | Prototype | 298A | In progress |
| D11 | Model 1 — Demo-conditioned ACT/VLA (**complete**) | Prototype | 298A | Planned |
| D12 | Model 2 — Diffusion policy (prototype) | Prototype | 298A/B | Planned |
| D13 | Model 3 — VLM → DSL → skills (prototype) | Prototype | 298A/B | In progress |
| D14 | Model 4 — Cloth world model + MPC (prototype) | Prototype | 298A/B | Planned |
| D15 | FoldDemo-60 dataset (60 consented videos; 7/3 split) | Data | 298A | Planned |
| D16 | Data manifests (source, checksum, licence, date) | Data | 298A | In progress |
| D17 | Released code repository + reproducibility scripts | Released artifact | 298B | Ongoing |
| D18 | L0–L3 comparison, perturbation study, failure taxonomy | Report/results | 298B | Planned |
| D19 | Reduced-scope hardware demonstration (SO-101) | Production/demo | 298B | Contingent |

## 1.3.2 Acceptance notes

- **Reports** follow the course rubric and IEEE referencing.
- **Prototypes** are accepted through the shared harness only (no model self-reports); Model 1 must
  reach ≥80% L0 success on dev procedures to count as *complete* in 298A.
- **Development applications** are accepted at their gates: the data contract must be ratified by all
  five members; the harness must pass Gate 1 with a random agent.
- **Data** is never committed to the repository; manifests (D16) are the committed record. FoldDemo-60
  requires consent/IRB clearance before collection.
- The **hardware demonstration (D19)** is explicitly contingent: a "maybe" on hardware is planned as a
  "no", and the core comparison is delivered in simulation regardless.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 1.4 Technology and Solution Survey

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · Draft 7 October 2026

---

## 1.4.1 Scope

This section surveys the **tools, products and frameworks** we could build the system *with* —
simulation engines, policy libraries, perception models, the vision-language model, and compute.
It is distinct from §1.5 (Literature Survey), which surveys the research *papers and their claims*
(DITTO, Diffusion Policy, ACT, and so on). Where a paper and a tool share a name, the tool is
assessed here on engineering grounds — licence, maturity, cost, and fit to our action space — and
the research contribution is assessed in §1.5.

The comparison axes are: **what it does / our use**, **licence**, **maturity**, **cost**, and
**fit to our action space** (the shared `Obs`/`Action` contract: end-effector delta pose plus
gripper, clipped to `MAX_D_POS` 0.05 m and `MAX_D_ROT` 0.15 rad per step).

## 1.4.2 Comparison

| Tool | Category | What it does / our use | Licence | Maturity | Cost | Fit — decision |
|---|---|---|---|---|---|---|
| **SoftGym** (NVIDIA FleX) | Simulation | Deformable-cloth simulation; our garment-folding environment and episode generator | SoftGym MIT; FleX SDK free, closed | Research-grade, actively used in cloth-manip papers | $0 (GPU time only) | Core action space is cloth; FleX models deformation. **Adopt — primary simulator.** |
| **LeRobot** (Hugging Face) | Policy library + hardware | ACT and diffusion policy backbones; SO-101 teleoperation and `LeRobotDataset` format | Apache 2.0 | Mature, large active community | $0 | Supplies Model 1 (ACT) and Model 2 (diffusion) backbones and the SO-101 interface; matches our delta-pose action space. **Adopt.** |
| **diffusers** (Hugging Face) | Generative modelling | Diffusion action head for Model 2 | Apache 2.0 | Mature, widely deployed | $0 | Reuse a maintained DDPM/DDIM rather than writing one; action head only, encoder frozen from Model 1. **Adopt — Model 2.** |
| **Qwen2.5-VL** (Alibaba) | Vision-language model | Demo video → ordered DSL subgoals for Model 3, fine-tuned with LoRA | Apache 2.0 | Current-generation VLM, active releases | $0 (open weights) | Strong video+text grounding; emits our DSL under LoRA. **Adopt — Model 3 emitter.** |
| **SAM** (Segment Anything, Meta) | Perception | Garment mask segmentation feeding the landmark stack | Apache 2.0 | Mature, de-facto standard | $0 | Produces the cloth masks the `Obs` schema requires. **Adopt — perception.** |
| **RunPod** | Cloud compute | On-demand GPU overflow for peak/large-VRAM jobs | Commercial (pay-as-you-go) | Mature managed service | A100 80 GB $1.19–1.59/hr | University cluster is primary; cloud absorbs deadline peaks (diffusion, MPC). **Adopt — as needed.** See §2.4. |
| **Isaac Sim / GarmentLab** (NVIDIA) | Simulation | Photoreal GPU simulation with garment assets | NVIDIA licence, free | Powerful but heavyweight | $0 (GPU time only) | Setup and compute cost exceed the 298A benefit; SoftGym already covers the testbed. **Reject for 298A** (revisit in 298B if photorealism is needed). |
| **ROS / MoveIt** | Middleware / planning | Robot middleware and motion planning | BSD / Apache 2.0 | Mature, industry standard | $0 | Our pipeline is simulation-first and drives SO-101 through LeRobot; ROS adds integration overhead without a 298A payoff. **Reject for 298A.** |

## 1.4.3 Selection rationale

The stack is chosen to hold the experimental contract fixed while varying only architecture:

- **Simulation — SoftGym over Isaac Sim/GarmentLab.** The claim is tested on deformable cloth,
  which FleX simulates directly; SoftGym is already stood up (PyFlex Docker container, 09/22
  minutes). Isaac Sim/GarmentLab would add photorealism we do not need in 298A at a real setup and
  GPU cost, so it is explicitly deferred.
- **Policies — LeRobot + diffusers.** Both Model 1 (ACT) and Model 2 (diffusion) reuse maintained
  implementations so the only thing that differs between them is the action head — Model 2 reuses
  Model 1's encoder verbatim. Writing either from scratch would risk introducing an implementation
  difference that invalidates the comparison.
- **Reasoning — Qwen2.5-VL + LoRA.** The hierarchical model needs a VLM that grounds a video
  demonstration into language-like subgoals; Qwen2.5-VL is open-weight and fine-tunes cheaply with
  LoRA on our BiFold-derived DSL pairs.
- **Perception — SAM.** Open, mature, and sufficient to produce the masks the `Obs` schema needs.
- **Compute — university cluster, RunPod for overflow.** The cluster is the free primary; RunPod
  covers the diffusion/MPC peaks that the revised GPU-hour budget exposes (see §2.4).
- **Rejected for 298A — ROS/MoveIt and Isaac Sim/GarmentLab**, on cost-to-benefit grounds rather
  than capability. Both remain options for a 298B hardware or photorealism extension.

All adopted software is open-source (Apache 2.0 / MIT), so the software line of the budget is
\$0; the only paid resources are optional hardware and cloud-GPU overflow, costed in §2.4.

---

## Sources

Pricing figures referenced here are detailed with retrieval dates in §2.4 (Resource Plan).
Licences are the projects' stated licences as of 7 October 2026.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 1.5 Literature Survey of Existing Research

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Sujith Dugyala (§1.5) · draft prepared by Zoheb Waghu · 7 October 2026

---

## 1.5.1 Scope and method

This section surveys the **research papers** that define the design space for zero-update,
one-shot garment folding, and classifies each by the policy representation it advances. It is
distinct from §1.4 (Technology & Solution Survey), which compares the *tools* we build with;
here the unit of analysis is a *paper and its claim*. Software named in §1.4 (SoftGym, LeRobot,
Qwen2.5-VL) appears below only where a paper *is* the dataset or environment it introduced.

The survey is organised by the project's **five policy families** — the same spine as the ZUPA
comparison itself — plus the evaluation protocol we adopt. For each paper we state its
**classification**, its **contribution**, and the **limitation ZUPA addresses**. The structure
follows the rubric's requirement for "classification, justifications and contributions" and a
"comparison among relevant research papers" (§1.5.3).

## 1.5.2 Survey by family

### (1) Trajectory imitation
**DITTO** [1] performs one-shot imitation from a single RGB-D human video. Offline it segments the
manipulated object and extracts its relative trajectory; online it re-detects the objects, **warps**
the demonstrated trajectory into the current scene via dense correspondence (LoFTR/RAFT), and
executes. *Contribution:* a geometric, training-free route from one demonstration to a robot
trajectory, with reported relative-pose errors (Table II; LoFTR 0.2226 rad / 0.0387 m). *Limitation
ZUPA addresses:* the method assumes a rigid object with a canonical 6-DoF pose; cloth admits no such
pose, so pose-conditioned trajectory warping is expected to degrade. DITTO is ZUPA's **baseline**,
and because it reports no quantitative task-success rates, our garment success numbers are a
contribution rather than only a reproduction.

### (2) End-to-end policy learning
**ACT** [2] introduces Action Chunking with Transformers: a CVAE predicts chunks of future actions
with temporal ensembling, learned from teleoperated demonstrations on low-cost bimanual hardware.
*Contribution:* precise, reactive bimanual control from ~50 demonstrations. *Limitation ZUPA
addresses:* ACT learns a task from many demonstrations and does not transfer to an unseen procedure
without training. ZUPA conditions an ACT-style policy on a **single** demonstration at inference with
frozen weights (Model 1), testing whether end-to-end prediction can execute a new procedure.

### (3) Generative action modelling
**Diffusion Policy** [3] models the action as a conditional denoising diffusion process over action
sequences, capturing the multimodality of valid behaviours. *Contribution:* robust visuomotor
policies that represent many valid trajectories rather than averaging them. *Limitation ZUPA
addresses:* like ACT it is trained per task. ZUPA reuses Model 1's encoder verbatim and swaps only
the action head (Model 2), isolating whether multimodal generation helps under zero-update transfer.

### (4) Hierarchical and symbolic reasoning
**VoxPoser** [4] uses an LLM and VLM to compose 3D value maps (affordances and constraints) that a
planner optimises, achieving zero-shot manipulation from language. *Contribution:* language-grounded,
training-free composition of manipulation behaviour. *Limitation ZUPA addresses:* it is driven by a
language *instruction* and targets largely rigid tasks, not a deformable procedure shown once on
video. **BiFold** [5] repurposes a pretrained vision-language model to predict bimanual pick-and-place
for cloth folding and contributes a dataset of auto-parsed actions aligned to language instructions.
*Contribution:* state-of-the-art language-conditioned folding and the aligned-language data that makes
it trainable. *Limitation ZUPA addresses:* BiFold maps language directly to actions using templated
sentences rather than a compositional subgoal grammar, and is not one-shot from a human video. ZUPA
uses BiFold's language as **supervision for a video→DSL translator** and adds an explicit, verifiable
DSL layer between perception and skills (Model 3).

### (5) Model-based control
**Learning to Unfold Cloth** [6] scales world models to deformable objects, building on a DreamerV2
dynamics model with surface-normal inputs and model-based reinforcement learning. *Contribution:*
evidence that learned dynamics can drive cloth unfolding. *Limitation ZUPA addresses:* the policy is
learned per task through environment interaction. ZUPA tests predictive replanning (a forward model
with MPC) under the same zero-update, one-shot constraint as the other conditions (Model 4).

### Evaluation protocol
**The Imitator Game** [7] benchmarks imitative ability *beyond action prediction* with a four-level
ladder (L0–L3) that progressively widens the gap between the demonstration and the robot's scene, and
reports that nine state-of-the-art models are stable from L0–L2 but **collapse at L3** (functional
substitution), with every model below 13% zero-shot success. *Role in ZUPA:* we adopt the L0–L3 ladder
as our **evaluation protocol only** (never as training data); it motivates the generalisation axis on
which all five ZUPA conditions are compared.

## 1.5.3 Comparison among relevant research papers

| Paper | Family | Input | One-shot / zero-update? | Object type | Evaluation | Key limitation vs ZUPA |
|---|---|---|---|---|---|---|
| DITTO [1] | Trajectory imitation | 1 RGB-D human video | Yes (training-free) | Rigid | Relative pose error (Table II) | No canonical pose for cloth |
| ACT [2] | End-to-end policy | ~50 teleop demos | No (per-task training) | Rigid/articulated | Task success | Not one-shot on unseen procedure |
| Diffusion Policy [3] | Generative action | Per-task demos | No (per-task training) | Rigid | Task success | Per-task; multimodality untested under zero-update |
| VoxPoser [4] | Hierarchical/symbolic | Language instruction | Yes (zero-shot) | Mostly rigid | Task success | Instruction- not demo-driven; rigid |
| BiFold [5] | Hierarchical/language | Language + image | No (trained) | Cloth | Folding benchmark | Language→action, not compositional DSL; not one-shot video |
| Learning to Unfold Cloth [6] | Model-based | Interaction (RL) | No (per-task RL) | Cloth | Unfolding success | Learned per task via interaction |
| The Imitator Game [7] | Evaluation protocol | Human demo + scene | — (benchmark) | Mixed (6 domains) | L0–L3 ladder | Benchmarks collapse; does not compare representations on cloth |

## 1.5.4 Synthesis and the gap ZUPA fills

The works share one motivation — generalise manipulation from minimal task-specific training — but
diverge sharply in method: geometric trajectory warping [1], end-to-end action regression [2],
generative action distributions [3], language-composed value maps [4], VLM language-to-action [5],
and learned dynamics with planning [6]. Each is state-of-the-art within its own paradigm and on its
own benchmark. **None, however, holds the data budget, embodiment, sensors, action limits, and
evaluation fixed while varying only the policy representation, on deformable garments, from a single
demonstration with frozen weights.** The Imitator Game [7] shows that performance collapses once the
demonstration-to-scene gap is widened (L3), but it does not compare representations under a zero-update
constraint on cloth. That controlled, matched comparison is ZUPA's contribution: the five families
above become five conditions tested under one harness, so architecture is the only free variable.

---

Full bibliographic details for all cited works are in the IEEE reference list
(`ZUPA_References_IEEE`). In-text markers [1]–[7] above correspond to that list.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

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



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2.2 Project Development Methodology

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Vidushi Verma · Draft 4 October 2026

---

## 2.2.1 Lifecycle model

We adopt **CRISP-DM** (Cross-Industry Standard Process for Data Mining) as the governing
lifecycle, extended with one additional stage required by intelligent systems that act in an
environment rather than scoring a static dataset.

### Why CRISP-DM, and what we changed

CRISP-DM assumes a fixed dataset that is understood, prepared, modelled and evaluated. A robot
learning system differs in two ways that the standard six stages do not cover:

1. **The data is generated by an environment we build.** Our training episodes do not exist
   until a simulator and an action interface exist. Data preparation is therefore preceded by
   environment construction, not by data acquisition.
2. **Evaluation is an execution, not a scoring pass.** A model is assessed by acting in the
   world and changing it, so the evaluation apparatus is itself an engineered artefact that must
   be built and validated before any model is trained.

We therefore insert **Stage 2a — Environment and Interface Construction** between Data
Understanding and Data Preparation, and we treat Evaluation as a stage with its own acceptance
criteria rather than a reporting step.

### Stage mapping

| CRISP-DM stage | ZUPA phase | Principal activities | Owner |
|---|---|---|---|
| **1. Business understanding** | Phase 0 | Problem framing; the zero-update constraint; the research question; success criteria | all |
| **2. Data understanding** | Phase 2 (early) | Source survey, ingest, exploratory data analysis, data-quality assessment | Liza, Shreya |
| **2a. Environment and interface construction** *(added)* | Phase 1 | Shared data contract; SoftGym environment; programmatic success function; evaluation harness | Shreya |
| **3. Data preparation** | Phase 2 | Cleaning, mask and landmark extraction, schema conformance, **split freezing** | Liza |
| **4. Modeling** | Phases 3, 4, 6 | Baseline reproduction, then four model families | Sujith, Vidushi, Zoheb |
| **5. Evaluation** | Phases 7, 8 | L0–L3 ladder, perturbation trials, ablations, matched statistics | Shreya |
| **6. Deployment** | Phase 9 | Reduced hardware demonstration, released code, failure taxonomy, final report | all |

### Where the loops are

CRISP-DM is iterative rather than linear. Our three feedback loops:

- **Data understanding ⇄ data preparation.** EDA findings change cleaning decisions. Landmark
  visibility rates, for example, determine whether multi-view fusion is required.
- **Modeling ⇄ evaluation.** Ablations feed back into model design within a phase — but **only
  on development procedures.** The held-out set is never part of this loop.
- **Evaluation ⇄ environment.** If the success function disagrees with human judgement, the
  function is corrected before any further data is collected.

---

## 2.2.2 Development process

### Phase gates

Phases do not overlap freely. Two gates carry explicit, falsifiable pass conditions, and work
downstream of a gate does not begin until it passes.

| Gate | Pass condition | Blocks |
|---|---|---|
| **Gate 1** | A random-action agent runs end to end through the harness and emits a valid `TrialRecord`; the success function returns a sensible outcome | Phases 2 and 3 |
| **Gate 3** | DITTO's Table II reproduced within a stated tolerance on rigid-object data, with deviations explained in writing; garment failure modes attributed per pipeline stage | Phase 4 |

**If a gate fails,** the phase repeats rather than the schedule sliding. Gate 3 exists because a
baseline that fails on cloth is only evidence if it is first shown to work as published — without
the rigid-object reproduction, failure is indistinguishable from mis-implementation.

### Iteration cadence

| Cadence | Activity |
|---|---|
| **Two-week cycles** | Linear cycles aligned to phase boundaries; issues assigned to one owner |
| **Monday standup, 30 min** | Blockers only, not status reporting |
| **Wednesday integration** | A rotating integration owner merges to `main` and runs the smoke test |
| **Friday evidence** | **Each owner posts one plot or one number.** Not prose. |
| **Cycle close** | What moved, what is at risk, what is re-scoped |

The Friday rule exists to make progress reports assemblable from accumulated evidence rather
than written retrospectively.

### Version control and integration

- **Branch per person**, pull request into `main`; `main` is the shared foundation everyone
  builds against.
- **Changes to `interfaces/schema.py` require agreement from all five members.** It is the
  experimental contract: if two members build against different observation or action formats,
  the comparison between their models is meaningless.
- **Continuous integration** runs the test suite before the style checker, so a lint issue can
  never mask a genuine test failure.
- Data is never committed; manifests recording source, checksum, licence and acquisition date are.

### Quality controls specific to this project

Because the project's claim is a controlled comparison, several methodological safeguards are
enforced mechanically rather than by discipline:

| Control | Mechanism |
|---|---|
| **Zero-update constraint** | Loaders raise `HeldOutLeakError` on a held-out procedure in a training split |
| **Frozen splits** | `configs/splits.yaml` committed and not reopened until the single main-comparison run |
| **Evaluation built before models** | Makes it structurally difficult to tune against the test set |
| **Matched trials** | *(procedure, level, seed)* determines the initial state, so all five conditions face an identical scene |
| **Pre-registered predictions** | `docs/PREDICTIONS.md` committed before any held-out evaluation, converting a comparison into a set of falsifiable predictions |
| **Fairness controls held constant** | Training-data budget, embodiment, sensor configuration, action limits, seeds and reporting protocol are identical across conditions; architecture is the only free variable |

---

## 2.2.3 Toolchain

| Concern | Tool |
|---|---|
| Source control, review, CI | GitHub, GitHub Actions |
| Task and cycle management | Linear |
| Environment reproducibility | Conda with pinned specification, Docker for the PyFlex/SoftGym backend |
| Simulation | SoftGym (NVIDIA FleX) |
| Policy implementations | LeRobot, PyTorch, diffusers |
| Perception | SAM-class segmentation, keypoint detection |
| Vision-language reasoning | Qwen2.5-VL with LoRA |
| Experiment tracking | Logged trial records, fixed seeds, versioned checkpoints |

---

## 2.2.4 Risk-driven sequencing

The order of work is set by risk, not by document order. Three principles:

1. **The longest-lead item starts first.** Data extraction and cleaning gate the exploratory
   analysis, which gates the pipeline demonstration.
2. **The item with the hardest external dependency is booked earliest** — equipment
   availability, dataset access approvals, and assessment slots are not under team control.
3. **The only model that must *finish* in 298A is Model 1.** Models 2 to 4 are prototyped in
   298A and completed in 298B, which keeps the critical path short and the semester's headline
   result achievable.

### Critical path

> shared data contract → success function → evaluation harness → training episodes → Model 1

Every other stream has slack against this chain. This is the path marked on the PERT chart in
§2.5, and it is the sequence that determines whether DATA 298A produces a demonstrable result.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2.3 Project Organization Plan (Work Breakdown Structure)

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu (WBS assembly) · 7 October 2026

Owners: **A** Liza Lad · **B** Shreya Akotiya · **C** Sujith Dugyala · **D** Vidushi Verma ·
**E** Zoheb Waghu. Deliverable IDs (Dn) refer to §1.3.

---

## 2.3.1 Structure

The project is decomposed hierarchically into **phases → deliverables → work packages**, numbered
`1.p.d`. Decomposition is **incremental**: each phase is gated, and work downstream of a gate does not
begin until it passes. Phases 0–5 fall in 298A; Phase 6+ in 298B.

## 2.3.2 Work breakdown

**1 ZUPA — one-shot zero-update garment folding**

- **1.1 Phase 0 — Unblock** *(Week 1)*
  - 1.1.1 Repository, environment pinning, CI *(E/all, D17)*
  - 1.1.2 Hardware go/no-go: 2 followers + 1 leader + 3 cameras *(all)*
  - 1.1.3 Linear board, cycles, admin gaps *(all)*
- **1.2 Phase 1 — Interfaces & simulation → Gate 1** *(Weeks 1–3)*
  - 1.2.1 Data contract: `schema.py` + landmark vocabulary *(all, D5)*
  - 1.2.2 Success function + thresholds (TAU, EPS) *(B)*
  - 1.2.3 SoftGym environment exposing `Obs`/`Action` *(B, D6)*
  - 1.2.4 Evaluation harness + metrics + perturbations *(B, D7)*
- **1.3 Phase 2 — Data** *(Weeks 2–6)*
  - 1.3.1 Dataset ingest: Flat'n'Fold, VR-Folding, BiFold *(A/E, D16)*
  - 1.3.2 Perception stack: masks + landmarks *(A, D8)*
  - 1.3.3 FoldDemo-60: IRB/consent → record → 7/3 split *(A/all, D15)*
  - 1.3.4 ~2,500 SoftGym episodes (dev procedures) *(B/D)*
  - 1.3.5 BiFold → DSL pairs; grammar + parser + skills *(E, D9)*
- **1.4 Phase 3 — Baseline (DITTO) → Gate 3** *(Weeks 3–6)*
  - 1.4.1 Stand up DITTO (RAFT/LoFTR correspondence) *(C)*
  - 1.4.2 Reproduce Table II on rigid data *(C, D10)*
  - 1.4.3 Transfer to garments; per-stage failure attribution *(C)*
- **1.5 Phase 4 — Models** *(Weeks 5–9)*
  - 1.5.1 Shared demo encoder (frozen) *(D)*
  - 1.5.2 Model 1 — ACT/VLA, **complete in 298A** *(D, D11)*
  - 1.5.3 Model 2 — Diffusion (prototype) *(D, D12)*
  - 1.5.4 Model 3 — VLM → DSL → skills (prototype) *(E, D13)*
  - 1.5.5 Model 4 — world model + MPC (prototype) *(C, D14)*
- **1.6 Phase 5 — Close-out** *(Weeks 9–10)*
  - 1.6.1 L0 fold in simulation *(all)*
  - 1.6.2 298A report + workbook consolidation *(all, D3)*
- **1.7 Phase 6+ — 298B** *(next semester)*
  - 1.7.1 Complete Models 2–4 *(C/D/E)*
  - 1.7.2 L0–L3 comparison + perturbation study *(B, D18)*
  - 1.7.3 Failure taxonomy *(A/E)*
  - 1.7.4 Reduced-scope hardware demo + code release *(C/E, D19)*

## 2.3.3 Responsibility summary

| Stream | Member | Primary work packages | 298A deliverables |
|---|---|---|---|
| A | Liza | 1.3.1–1.3.3 (data, perception, FoldDemo-60) | D8, D15, D16 |
| B | Shreya | 1.2.2–1.2.4, 1.3.4 (sim, harness, episodes) | D6, D7 |
| C | Sujith | 1.4 (DITTO), 1.5.5 (Model 4) | D10 |
| D | Vidushi | 1.5.1–1.5.3 (encoder, Models 1–2), repo | D11, D12 |
| E | Zoheb | 1.3.5, 1.5.4 (DSL, BiFold, Model 3) | D9, D13 |

**Incremental assurance.** Gate 1 (1.2.4) blocks Phases 2–3; Gate 3 (1.4.2) blocks Phase 4.
The critical path runs 1.2.1 → 1.2.2 → 1.2.4 → 1.3.4 → 1.5.2 (data contract → success function →
harness → episodes → Model 1); see §2.5 for the Gantt and PERT.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2.4 Resource Plan and Costs

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · Draft 7 October 2026

---

## 2.4.1 Summary

The core five-condition comparison **completes in simulation** on the university GPU cluster, so
the project is deliverable at **near-zero marginal cost**: all software is open-source, and
primary compute is the cluster. Two cost lines are real: **cloud-GPU overflow** for deadline
peaks and large-VRAM jobs (~\$320), and the **optional physical-robot path** (~\$1,590) that is
contingent on the Phase 0 hardware go/no-go. All figures below are live vendor prices with the
retrieval date stated; none are estimated.

## 2.4.2 Cost table

| Category | Item | Spec | Unit cost (retrieved) | Qty | Line total | Justification |
|---|---|---|---|---|---|---|
| Hardware | SO-ARM101 kit | 1 leader + 1 follower, servo kit (w/o 3D parts), Seeed Studio | \$220 (7 Oct 2026) | 2 | \$440 | Bimanual folding needs 2 followers; 1 kit's leader drives teleoperation, the second is a spare |
| Hardware | 3D-printed arm parts | Printed in-house on dept. printer | \$0 (filament ~\$35 if outsourced) | 3 | \$0 | Kits ship without 3D parts; printed locally |
| Hardware | RGB-D camera | Intel RealSense D435 | \$314 (7 Oct 2026) | 3 | \$942 | Three views mitigate self-occlusion, the dominant perception failure |
| Hardware | Portable SSD | Samsung T7 1 TB (USB 3.2) | \$209 (5 Oct 2026) | 1 | \$209 | Local, durable backup of raw + processed data |
| **Hardware subtotal** | | | | | **\$1,591** | *Contingent on hardware go/no-go; sim-only path is \$0* |
| Compute | University cluster GPU | 24 GB VRAM | \$0 | — | \$0 | Primary training and evaluation |
| Compute | Cloud GPU overflow | RunPod A100 80 GB (Secure Cloud) | \$1.59/hr (7 Oct 2026) | ~200 hr | ~\$318 | Deadline peaks + diffusion/MPC jobs exceeding 24 GB VRAM |
| Storage | Working datasets | ~200 GB (VR-Folding ~80 GB + episodes + checkpoints) | \$0 (cluster/NAS) | — | \$0 | University storage; RunPod charges no ingress/egress |
| Software | PyTorch, SoftGym, LeRobot, diffusers, SAM, Qwen2.5-VL | Open-source | \$0 | — | \$0 | Licences listed in §2.4.4 |
| **Total (sim-first)** | | | | | **~\$320** | Cloud overflow only |
| **Total (with hardware)** | | | | | **~\$1,911** | If the hardware path is approved |

Cloud alternative for reference: Lambda A100 40 GB is \$1.99/hr and A100 80 GB SXM \$2.79/hr
(7 Oct 2026); RunPod Community Cloud A100 is \$1.19/hr. RunPod Secure at \$1.59/hr is the planning
rate for reliability during deadline windows.

## 2.4.3 Compute re-budget

The original **400 GPU-hour** estimate predates Model 2 (diffusion) and Model 4 (world model +
MPC). Diffusion heads take many more sampling steps than ACT, and MPC scores *K* candidate
rollouts per control step at evaluation time across roughly 600–1,500 episodes. The revised
estimate is **~800 GPU-hours**:

| Workload | Est. GPU-hours |
|---|---|
| Perception (SAM fine-tune + landmark detector) | ~60 |
| SoftGym episode generation (~2,500 episodes) | ~80 |
| DITTO baseline (LoFTR/RAFT) | ~40 |
| Model 1 — ACT | ~80 |
| Model 2 — Diffusion (extra sampling steps) | ~180 |
| Model 3 — Qwen2.5-VL LoRA | ~60 |
| Model 4 — world model + MPC (K-rollout eval) | ~250 |
| Evaluation sweeps (5 conditions × L0–L3 + perturbations, matched trials) | ~50 |
| **Total** | **~800** |

**How the gap is closed.** The university cluster carries the bulk at \$0. Cloud overflow is
budgeted at **~200 hours** on RunPod A100 (~\$318) for two situations the cluster cannot absorb:
deadline-driven peaks where jobs queue, and the diffusion/MPC jobs that need >24 GB VRAM. At
\$1.59/hr this is a hard cap; Community Cloud (\$1.19/hr) lowers it further if reliability allows.

## 2.4.4 Software licences

| Software | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| SoftGym | MIT (FleX SDK free, closed-source) |
| LeRobot | Apache 2.0 |
| diffusers | Apache 2.0 |
| Segment Anything (SAM) | Apache 2.0 |
| Qwen2.5-VL | Apache 2.0 |

All adopted software is open-source and free for research use; the software budget is \$0.

---

## Sources (retrieved 7 October 2026 unless noted)

- SO-ARM101 kit — Seeed Studio: <https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html> (kit from \$220)
- Intel RealSense D435 — Intel RealSense Store: <https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435.html> (\$314; D435i \$334)
- Samsung T7 1 TB SSD — Walmart listing \$209 (retrieved 5 Oct 2026): <https://www.samsung.com/us/memory-storage/portable-ssd/portable-ssd-t7-usb-3-2-1tb-blue-sku-mu-pc1t0h-am/>
- RunPod GPU pricing — <https://www.runpod.io/pricing> (A100 80 GB Secure \$1.59/hr, Community \$1.19/hr)
- Lambda GPU pricing — <https://lambda.ai/service/gpu-cloud> (A100 40 GB \$1.99/hr, A100 80 GB SXM \$2.79/hr)



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# 2.5 Project Schedule

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu (chart assembly) · 7 October 2026

Owners: **A** Liza Lad (data & perception) · **B** Shreya Akotiya (simulation + evaluation harness) ·
**C** Sujith Dugyala (DITTO baseline, Model 4) · **D** Vidushi Verma (Model 1 + shared encoder, Model 2) ·
**E** Zoheb Waghu (BiFold + DSL, Model 3). Status as of **Week 1, 7 Oct 2026**.

---

## 2.5.1 Gantt chart — schedule, owners, and deliverable status

Tasks, timeline (298A weeks; 298A runs Oct 2026 → ~12 Dec 2026), responsible member, and status.

| # | Task / deliverable | Phase | Owner | Weeks | Status |
|---|---|---|---|---|---|
| T1 | Repo, environment pinning, CI, Linear board | 0 | all / E (infra) | 1 | ✅ Done |
| T2 | Hardware go/no-go (2 followers + 1 leader + 3 cams) | 0 | all | 1 | 🟡 In progress |
| T3 | Data contract `schema.py` + landmark vocabulary | 1 | all | 1–2 | 🟡 In progress |
| T4 | Success function + thresholds (TAU, EPS) | 1 | B | 2–3 | ⬜ Not started |
| T5 | SoftGym env exposing `Obs`/`Action` | 1 | B | 1–3 | 🟡 In progress |
| T6 | Evaluation harness → **Gate 1** | 1 | B | 3 | ⬜ Not started |
| T7 | Data ingest + perception (masks, landmarks) | 2 | A | 2–6 | 🟡 In progress |
| T8 | FoldDemo-60 recording (IRB/consent) | 2 | A + all | 2–6 | ⬜ Not started |
| T9 | ~2,500 SoftGym episodes (dev procedures) | 2 | B + D | 4–6 | ⬜ Not started |
| T10 | DITTO reproduction (Table II) → **Gate 3** | 3 | C | 3–6 | 🟡 In progress |
| T11 | Shared demo encoder (frozen) | 4 | D | 5–7 | ⬜ Not started |
| T12 | Model 1 — ACT (**must finish 298A**) | 4 | D | 5–9 | ⬜ Not started |
| T13 | Model 2 — Diffusion (prototype) | 4 | D | 7–9 | ⬜ Not started |
| T14 | **BiFold ingest + DSL grammar + parser** | 2/4 | **E** | 2–8 | 🟢 Scaffolded |
| T15 | **Model 3 — VLM→DSL→skills (prototype)** | 4 | **E** | 5–9 | 🟡 In progress |
| T16 | Model 4 — world model + MPC (prototype) | 4 | C | 7–9 | ⬜ Not started |
| T17 | L0 fold in simulation + 298A report | 5 | all | 9–10 | ⬜ Not started |

![ZUPA 298A Gantt chart — tasks, timeline, owner, and deliverable status](assets/zupa_gantt.png)

## 2.5.2 PERT chart — tasks, dependencies, and critical path

Dependency network (each task lists its predecessors). The **critical path** is marked ★.

| Task | Depends on | On critical path |
|---|---|---|
| T3 Data contract | — | ★ |
| T4 Success function | T3 | ★ |
| T5 SoftGym env | T3 | |
| T6 Eval harness (Gate 1) | T4, T5 | ★ |
| T7 Perception | T3 | |
| T9 Episodes | T5, T7 | ★ |
| T10 DITTO | T7, T8 | |
| T11 Demo encoder | T3 | |
| T12 Model 1 (finish) | T9, T11, T6 | ★ |
| T13 Model 2 | T12 | |
| T14 BiFold + DSL (E) | T3 | |
| T15 Model 3 (E) | T14, T7, T6 | |
| T16 Model 4 | T9, T6 | |
| T17 Close-out | T12, T15, T16 | ★ |

![ZUPA PERT chart — tasks, dependencies, and critical path (red)](assets/zupa_pert.png)

**Critical path:** `T3 data contract → T4 success function → T6 evaluation harness → T9 episodes →
T12 Model 1 → T17 close-out`. Every other stream (including Stream E's DSL/Model 3 line) has slack
against this chain. Model 1 is the only model that must *finish* in 298A, which is why it sits on the
critical path while Models 2–4 are prototyped and completed in 298B.



```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# References (IEEE)

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · 7 October 2026

---

IEEE reference format. In-text citations use bracketed numerals, e.g. [1]. Entries are ordered by
first appearance across the Workbook 1 sections. Verified against arXiv / publisher metadata on
7 October 2026.

[1] N. Heppert, M. Argus, T. Welschehold, T. Brox, and A. Valada, "DITTO: Demonstration imitation by
trajectory transformation," in *Proc. IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*,
2024. [Online]. Available: https://arxiv.org/abs/2403.15203

[2] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, "Learning fine-grained bimanual manipulation with
low-cost hardware," in *Proc. Robotics: Science and Systems (RSS)*, 2023. [Online]. Available:
https://arxiv.org/abs/2304.13705

[3] C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, "Diffusion
policy: Visuomotor policy learning via action diffusion," in *Proc. Robotics: Science and Systems
(RSS)*, 2023. [Online]. Available: https://arxiv.org/abs/2303.04137

[4] W. Huang, C. Wang, R. Zhang, Y. Li, J. Wu, and L. Fei-Fei, "VoxPoser: Composable 3D value maps
for robotic manipulation with language models," in *Proc. Conf. Robot Learning (CoRL)*, 2023.
[Online]. Available: https://arxiv.org/abs/2307.05973

[5] O. Barbany, A. Colomé, and C. Torras, "BiFold: Bimanual cloth folding with language guidance," in
*Proc. IEEE Int. Conf. Robotics and Automation (ICRA)*, 2025. [Online]. Available:
https://arxiv.org/abs/2501.16458

[6] J. Rome, S. James, and S. Ramamoorthy, "Learning to unfold cloth: Scaling up world models to
deformable object manipulation," *arXiv preprint* arXiv:2602.16675, 2026. [Online]. Available:
https://arxiv.org/abs/2602.16675

[7] X. Zhou *et al.*, "The Imitator Game: Benchmarking robot imitative ability beyond action
prediction," *arXiv preprint* arXiv:2608.22301, 2026. [Online]. Available:
https://arxiv.org/abs/2608.22301

[8] L. Zhuang, S. Fan, Y. Ru, F. Audonnet, P. Henderson, and G. Aragon-Camarasa, "Flat'n'Fold: A
diverse multi-modal dataset for garment perception and manipulation," *arXiv preprint*
arXiv:2409.18297, 2024. [Online]. Available: https://arxiv.org/abs/2409.18297

[9] X. Lin, Y. Wang, J. Olkin, and D. Held, "SoftGym: Benchmarking deep reinforcement learning for
deformable object manipulation," in *Proc. Conf. Robot Learning (CoRL)*, 2020. [Online]. Available:
https://arxiv.org/abs/2011.07215

---

## Notes on the three corrected citations (Workbook 1 review)

1. **DITTO venue.** Cited here as **IROS 2024**, confirmed by the arXiv:2403.15203 Comments field
   ("accepted at IROS 2024"). Earlier project notes treated the venue as unverified because the PDF
   body omits it; the arXiv metadata resolves it.
2. **DITTO authors.** Correct list is Heppert, Argus, Welschehold, Brox, and Valada (verified).
3. **The Imitator Game year.** Corrected to **2026** (arXiv:2608.22301, submitted 23 Aug 2026);
   earlier documents citing 2024 were in error.

