% ZUPA — Zero-Update Procedure Acquisition
% Team 4 · Akotiya · Dugyala · Lad · Verma · Waghu
% DATA 298A · San José State University · 7 Oct 2026

# Learning Unseen Manipulation Procedures from a Single Human Video

**ZUPA — Zero-Update Procedure Acquisition**

- A robot is shown **one** human video of a folding procedure it has never seen
- With weights **frozen** — no gradient updates, no fine-tuning — it must perform that procedure
- Garment folding is the **testbed**, not the subject
- Team 4 · DATA 298A/298B · San José State University

# The problem and why it matters

- Pretrained robots still fail to acquire a **new** procedure from a single demonstration
- **Garments are hard:** deformable, no stable 6-DoF pose, many valid folding trajectories
- So no method can succeed by pose-conditioned trajectory replay — folding is a *fair* test
- **Need:** learn an unseen procedure at test time **without updating weights**

# Research question and the rule

- **Question:** which *policy representation* most reliably turns one human demo into a successful
  fold — under identical data, embodiment, sensors, action limits, and evaluation?
- **The rule that defines the project:**
  > Exactly one demonstration at inference. It may condition perception, planning and action —
  > it may **never** produce a gradient update for the test procedure.
- Enforced in code: loaders raise on a held-out procedure in a training split

# Approach — a controlled comparison

- Implement **five policy representations** and run them under **identical** conditions
- **Architecture is the only free variable** — one shared observation/action contract, one harness
- Baseline is **not** one of the four models
- Deliverable in 298A: interfaces + simulation + baseline + Model 1 complete; Models 2–4 prototyped

# The five conditions

| | Representation | Hypothesis under test | Owner |
|---|---|---|---|
| Baseline — DITTO | object-motion trajectory | does trajectory transfer survive cloth? | C |
| Model 1 — ACT/VLA (SmolVLA) | direct action chunks | can end-to-end prediction execute a new procedure? | D |
| Model 2 — Diffusion | distribution over trajectories | does multimodality help? | D |
| Model 3 — Hierarchical | VLM → DSL subgoals → skills | does intent decomposition generalize? | **E** |
| Model 4 — World model + MPC | predicted cloth states | does predictive replanning improve recovery? | C |

# Data and evaluation

- **FoldDemo-60** — 60 consented human videos, 10 procedures (7 dev / 3 held-out) — primary benchmark
- **Flat'n'Fold** — perception pretraining (masks, landmarks); **VR-Folding** — one-shot demo inputs;
  **BiFold** — language-aligned folding → trains the Model 3 DSL translator
- ~**2,500** SoftGym / SO-101 episodes (dev procedures only)
- **Evaluation:** L0–L3 generalization ladder (*The Imitator Game*); matched trials — (procedure,
  level, seed) fixes the scene so all five conditions face identical states

# Methodology and schedule

- **Lifecycle:** CRISP-DM + an added *Environment & Interface Construction* stage
- **Gates:** Gate 1 (harness runs end-to-end) · Gate 3 (DITTO Table II reproduced before cloth)
- **Critical path:** data contract → success function → eval harness → episodes → Model 1
- Two-week cycles; Friday "one plot or one number"; evaluation built **before** the models

# Expected contributions and current progress

- **Contribution:** the first controlled, matched, **zero-update** comparison of five policy
  representations on deformable garments from a single video
- DITTO garment success numbers are a contribution (the paper reports none)
- **Progress:** repo/CI/data-contract up; perception + SoftGym + DITTO underway;
  **Stream E** DSL grammar, BiFold ingest, skill library and VLM→DSL→skills loop scaffolded (54 tests)
- **Next:** freeze the grammar, real BiFold parse ≥90%, train the Model 3 LoRA
