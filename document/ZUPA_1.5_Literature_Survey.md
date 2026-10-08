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
