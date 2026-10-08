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
