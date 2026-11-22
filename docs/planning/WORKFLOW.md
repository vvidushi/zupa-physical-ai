# ZUPA — Project Workflow & Execution Plan

**ZUPA (Zero-Update Procedure Acquisition)**
*Learning Unseen Manipulation Procedures from a Single Human Video*

Team 4 · DATA 298A/298B · San José State University
Akotiya · Dugyala · Lad · Verma · Waghu

**Plan start:** 4 October 2026 · **298A ends:** ~12 December 2026 · **298B:** Jan–May 2027

---

## 0. The one-paragraph version

A robot is shown **one** human video of a folding procedure it has never seen. With its weights
**frozen** — no gradient updates, no fine-tuning — it must perform that procedure. We test five
different ways of representing the demonstration, under identical data, robot, sensors, and
evaluation, so that **architecture is the only variable**. Garment folding is the testbed because
cloth has no canonical pose, which rules out the trivial "copy the trajectory" shortcut.

> **Guiding rule for this whole plan:** everything before Phase 4 exists to make the five-way
> comparison *valid*. If two people build against different observation or action formats, the
> comparison is meaningless and the project premise collapses.

---

## 1. Master pipeline

```mermaid
flowchart TD
    P0["PHASE 0 · Unblock<br/>Week 1<br/>repo · env · Linear · hardware decision"]
    P1["PHASE 1 · Interfaces + Sim<br/>Weeks 1-3<br/>data contract · success fn · SoftGym · eval harness"]
    G1{{"GATE 1<br/>random agent runs end-to-end<br/>and produces a TrialRecord"}}

    P2["PHASE 2 · Data<br/>Weeks 2-6<br/>download · convert · annotate · generate"]
    P3["PHASE 3 · Baseline<br/>Weeks 3-6<br/>reproduce DITTO Table II<br/>then transfer to cloth"]
    G3{{"GATE 3<br/>Table II reproduced<br/>cloth failures attributed"}}

    P4["PHASE 4 · Models<br/>Weeks 5-9<br/>M1 complete · M2-M4 prototyped"]
    P5["PHASE 5 · 298A Close<br/>Weeks 9-10<br/>L0 fold demo · report · deck"]

    P6["PHASE 6 · Complete M2-M4<br/>298B Weeks 1-6"]
    P7["PHASE 7 · Main comparison<br/>298B Weeks 5-10<br/>L0-L3, held-out opened"]
    P8["PHASE 8 · Perturbations + Ablations<br/>298B Weeks 9-13"]
    P9["PHASE 9 · Analysis + Delivery<br/>298B Weeks 12-16"]

    P0 --> P1 --> G1
    G1 --> P2
    G1 --> P3
    P3 --> G3
    P2 --> P4
    G3 --> P4
    P4 --> P5 --> P6 --> P7 --> P8 --> P9

    style G1 fill:#fff3cd,stroke:#d39e00,color:#000
    style G3 fill:#fff3cd,stroke:#d39e00,color:#000
    style P5 fill:#d1ecf1,stroke:#0c5460,color:#000
    style P9 fill:#d4edda,stroke:#155724,color:#000
```

---

## 2. The five conditions

All five receive the **identical** demo object and the **identical** initial state. Only the box in
the middle differs.

```mermaid
flowchart LR
    D["1 human video<br/>(held-out procedure)"] --> ENC
    O["Current observation<br/>RGB-D + mask + landmarks"] --> ENC
    ENC["Shared input<br/>(frozen weights)"]

    ENC --> B["BASELINE · DITTO<br/>object trajectory<br/>+ warp"]
    ENC --> M1["MODEL 1 · ACT/VLA<br/>direct action chunks"]
    ENC --> M2["MODEL 2 · Diffusion<br/>distribution over<br/>action sequences"]
    ENC --> M3["MODEL 3 · Hierarchical<br/>VLM to DSL to skills"]
    ENC --> M4["MODEL 4 · World model<br/>predict, plan, replan"]

    B --> H["SHARED EVAL HARNESS<br/>same seeds · same perturbations<br/>same success function"]
    M1 --> H
    M2 --> H
    M3 --> H
    M4 --> H

    H --> R["TrialRecord<br/>success · IoU · alignment<br/>timing · failure label"]

    style ENC fill:#e7e7ff,stroke:#4444aa,color:#000
    style H fill:#ffe7e7,stroke:#aa4444,color:#000
```

---

## 3. Data loading pipeline (detail)

Six sources, one schema. **Nothing reaches a model except through `zupa.interfaces.Obs`.**

```mermaid
flowchart TD
    subgraph SRC["RAW SOURCES"]
        A1["Flat'n'Fold<br/>1212 human + 887 robot<br/>multi-view RGB-D"]
        A2["VR-Folding<br/>Zarr, HuggingFace"]
        A3["BiFold<br/>language-annotated"]
        A4["FoldDemo-60<br/>self-recorded, 60 videos"]
        A5["SoftGym<br/>scripted experts"]
        A6["SO-101 teleop<br/>LeRobot, optional"]
    end

    subgraph ING["INGEST (scripts/ingest_*.py)"]
        B1["download + checksum<br/>to data/raw/"]
        B2["decode frames<br/>fixed FPS, fixed resolution"]
        B3["camera calibration<br/>intrinsics + extrinsics"]
    end

    subgraph PROC["PROCESS (zupa/perception/)"]
        C1["garment mask<br/>segmentation"]
        C2["landmark detection<br/>frozen vocabulary + visibility"]
        C3["contact / stage<br/>segmentation"]
        C4["language to DSL parse<br/>(BiFold only)"]
    end

    subgraph UNI["UNIFIED SCHEMA data/processed/"]
        D1["Obs records<br/>rgb, depth, K, T, mask,<br/>landmarks, t"]
        D2["Demo records<br/>T frames + procedure_id"]
        D3["Episode records<br/>(demo, obs, action) tuples"]
        D4["DSL pairs<br/>(video segment, subgoals)"]
    end

    subgraph CONS["CONSUMERS"]
        E1["Perception training<br/>R1"]
        E2["M1 + M2 training<br/>R2, R3"]
        E3["M3 VLM finetune<br/>R4"]
        E4["M4 forward model<br/>R5"]
        E5["Eval harness<br/>one-shot demo input"]
    end

    A1 & A2 & A3 & A4 & A5 & A6 --> B1 --> B2 --> B3
    B3 --> C1 --> C2 --> C3
    A3 --> C4
    C2 --> D1
    C3 --> D2
    D1 --> D3
    C4 --> D4
    D1 --> E1
    D3 --> E2
    D4 --> E3
    D3 --> E4
    D2 --> E5

    style UNI fill:#e7ffe7,stroke:#44aa44,color:#000
```

### 3.1 Directory layout

```
data/
  raw/                      # never edited, checksummed, gitignored
    flatnfold/
    vrfolding/
    bifold/
    folddemo60/
    softgym/
  interim/                  # decoded frames, calibration
  processed/                # the only thing models read
    obs/        *.zarr      # per-episode observation streams
    demos/      *.npz       # T-frame demo records
    episodes/   *.zarr      # (demo, obs, action) training tuples
    dsl/        *.jsonl     # (video segment, subgoal sequence) pairs
  manifests/
    flatnfold.json          # file list + sha256 + license + date obtained
    ...
configs/
  splits.yaml               # FROZEN after Phase 1. 7 dev / 3 held-out
```

### 3.2 Per-source loading steps

| # | Source | Steps | Owner | Done when |
|---|---|---|---|---|
| 1 | **Flat'n'Fold** | chase pending request → download → verify checksums → decode multi-view RGB-D → map their annotations to our landmark vocabulary → write `obs/` zarr | R1 | perception trains and reports mask IoU + landmark PCK on a held-out slice |
| 2 | **VR-Folding** | HF download → read Zarr → subsample to `T` frames per demo → run perception stack → write `demos/` | R1 | 1 demo loads and renders through `Obs` |
| 3 | **BiFold** | download → pair language annotation with its video segment → **write the sentence→DSL parser** → emit `dsl/*.jsonl` | R4 | ≥90% of BiFold sentences parse to valid DSL or are explicitly rejected |
| 4 | **FoldDemo-60** | consent + IRB check → record 10 procedures × 6 takes on the fixed rig → calibrate → perception → `demos/` → apply 7/3 split | R1 + all | 60 demos in schema, split frozen |
| 5 | **SoftGym** | scripted experts on **dev procedures only** → rollout → log `(demo, obs, action)` → `episodes/` | R2 + R5 | ~2500 episodes; a tiny policy overfits 10 of them to near-zero loss |
| 6 | **SO-101 teleop** | *only if hardware lands* → LeRobot record → convert LeRobotDataset → `episodes/` | R4 | 4 primitives recorded |

### 3.3 Loader contract

```python
# zupa/interfaces/loaders.py
load_demo(procedure_id, take) -> Demo          # T frames, the one-shot input
load_episodes(split, procedures) -> Dataset    # training tuples
load_dsl_pairs(split) -> Dataset               # Model 3 supervision
```

**Rules**
1. A loader called with a held-out `procedure_id` in `split="train"` **raises**. Enforce the
   zero-update constraint in code, not in discipline.
2. Every loader returns the same `Obs` dataclass. No model-specific preprocessing lives in the loader.
3. Caching is content-addressed; changing a preprocessing step changes the cache key.

---

## 4. PHASE 0 — Unblock (Week 1: Oct 4–10)

| # | Step | Owner | Done when |
|---|---|---|---|
| 0.1 | Create repo with the package layout below | integrator | `pip install -e .` works on all 5 machines; CI runs pytest |
| 0.2 | Pin environment: `environment.yml` + lockfile, CUDA, torch, lerobot, FleX | integrator | teammate rebuilds from scratch in <30 min |
| 0.3 | Linear board, 2-week cycles, epics = phases, **instructor + ISA as admins** | all | board URL exists (graded field) |
| 0.4 | 🔴 **Hardware go/no-go**: 2 SO-101 followers + 1 leader + 3 cameras | all | written yes/no. A "maybe" is a **no** — plan sim-only |
| 0.5 | Close admin gaps: Section/Topic numbers · Imitator Game citation (2024 vs 2026) · dataset licenses from each LICENSE file · 4-vs-5 member question | all | all fields filled |

```
zupa/
  configs/              # yaml per model and per experiment
  zupa/
    interfaces/         # schema.py, loaders.py   <- the contract
    perception/         # masks, landmarks, contact/stage
    envs/               # softgym wrappers, garment scenes
    models/
      ditto/ m1_act/ m2_diffusion/ m3_hier/ m4_wm/
    skills/             # grasp, fold, smooth, release
    eval/               # harness, metrics, perturbations, stats
  data/                 # gitignored
  scripts/              # ingest_*.py, run_eval.py
  tests/
```

---

## 5. PHASE 1 — Interfaces and simulation (Weeks 1–3: Oct 4–24)

**This phase decides whether the project works.** Nobody writes model code until 1.1 merges.

### 1.1 The data contract — `interfaces/schema.py`

```python
@dataclass
class Obs:
    rgb:  dict[str, np.ndarray]   # {cam_id: HxWx3 uint8}, fixed resolution
    depth: dict[str, np.ndarray]
    cam_K: dict[str, np.ndarray]  # intrinsics
    cam_T: dict[str, np.ndarray]  # extrinsics, world frame
    garment_mask: np.ndarray      # HxW uint8
    landmarks: dict[str, Landmark]
    t: float

@dataclass
class Landmark:
    xyz: np.ndarray    # (3,)
    uv:  np.ndarray    # (2,) pixel
    visible: bool      # <- self-occlusion must be representable

@dataclass
class Action:
    d_pos: np.ndarray  # (3,) metres, clipped to shared limits
    d_rot: np.ndarray  # (3,) axis-angle, clipped
    gripper: float     # [0,1]
```

**Landmark vocabulary — freeze now:**
`collar · shoulder_L · shoulder_R · sleeve_L_cuff · sleeve_R_cuff · hem_L · hem_R ·
corner_TL · corner_TR · corner_BL · corner_BR · centerline · fold_line_k`

**Why end-effector delta, not joint angles:** Model 3's entire claim is cross-embodiment
grounding. Joint-space actions would make that claim untestable.

**Shared constants:** action chunk size `H` (Models 1 and 2 must match), demo frame count `T`,
camera resolution, action clipping limits.

### 1.2 🔴 Programmatic success function

The hidden landmine. "Did the fold succeed?" must be a **function**, or 1,000 trials are impossible.

```python
def success(final: Obs, target: FoldTemplate) -> bool:
    return (iou(final.garment_mask, target.mask) >= TAU
            and max_landmark_error(final, target) <= EPS)
```

**Steps**
1. Build a canonical `FoldTemplate` per procedure from the demo's final frame
2. Choose `TAU` and `EPS`
3. **Validate:** hand-label 30 episodes, require ≥90% agreement with the function
4. If agreement is poor, fix the function *before* collecting anything

### 1.3 SoftGym bring-up
Install FleX → verify headless GPU rendering → build towel / t-shirt / long-sleeve scenes →
wrap as gym-style env exposing `Obs` and `Action`.
**Done when:** `python -m zupa.envs.demo --garment towel` renders and steps.

### 1.4 Drop GarmentLab from 298A
Isaac Sim is a separate multi-week bring-up. SoftGym supports every claim. Revisit in 298B only
if time exists. *(The proposal lists it; this is a deliberate, documented de-scope.)*

### 1.5 Evaluation harness — **built before the models**

```python
runner.run(model, procedure_id, level, seed, perturbation=None) -> TrialRecord
```

`TrialRecord` logs every obs, every action, success-function output, wall time, action count,
replan count, and an empty failure-label slot.
**Matched trials:** `(procedure_id, level, seed)` fully determines the initial state, so all five
models face the identical scene. Building eval first also makes it structurally hard to tune
against your own test set.

### 1.6 Freeze the splits
Write 7 dev / 3 held-out to `configs/splits.yaml`, commit, **and do not open it again.**
The held-out three are not looked at, debugged against, or plotted until 298B Phase 7.

### 🚪 GATE 1
A random-action agent runs end-to-end through the harness on a towel, produces a valid
`TrialRecord`, and the success function returns `False` sensibly.

---

## 6. PHASE 2 — Data (Weeks 2–6: Oct 11 – Nov 14, parallel with Phase 3)

See §3 for the full loading pipeline. Phase-level milestones:

| # | Step | Owner | Notes |
|---|---|---|---|
| 2.1 | Flat'n'Fold → perception stack trained | R1 | report mask IoU + landmark PCK; version the checkpoint |
| 2.2 | **Start consent/IRB paperwork in Week 2** | all | check whether SJSU IRB review is required for recording participants — lead time can be weeks and it **blocks** collection |
| 2.3 | Record FoldDemo-60 on the fixed rig | R1 + all | 10 procedures × 6 takes; metadata per video |
| 2.4 | Generate ~2500 SoftGym episodes, dev procedures only | R2 + R5 | sanity: overfit 10 episodes to near-zero loss |
| 2.5 | Skill library — **cut 7 primitives to 4**: grasp, fold, smooth, release | R4 | pull/align/regrasp become compositions or 298B work |

---

## 7. PHASE 3 — DITTO reproduction (Weeks 3–6: Oct 18 – Nov 14) · R2

```mermaid
flowchart LR
    S1["3.1 Stand up original<br/>RAFT · LoFTR · CNOS<br/>segmentation · grasp · Hands23"]
    S2["3.2 Reproduce Table II<br/>on DITTO's own rigid data"]
    S3["3.3 Transfer to garments<br/>per-stage failure attribution"]
    S1 --> S2 --> S3
    style S2 fill:#fff3cd,stroke:#d39e00,color:#000
```

### 3.2 — the number you must hit

| Corresp. | Detection | Rot [rad] | Trans [m] |
|---|---|---|---|
| RAFT | – | 0.2243 | 0.0401 |
| RAFT | CNOS | 0.2288 | 0.0441 |
| **LoFTR** | **–** | **0.2226** | **0.0387** |
| LoFTR | CNOS | 0.2417 | 0.0437 |

Secondary — Table I(a) tracking inlier rate: **LoFTR 89.4%**, RAFT 88.2%.
Use **LoFTR without CNOS**: best on both metrics and 10× faster (0.80 s vs 8.29 s).

> **This step is non-negotiable.** Without it, when DITTO fails on cloth a reviewer says
> *"you implemented it wrong."* With it, the failure is attributable to cloth.

> **Note:** DITTO reports **no quantitative task-success rates** — Section IV-D is prose only.
> So your garment success numbers for DITTO are a genuine contribution, not just a reproduction.
> Say this in the report.

### 3.3 — transfer
Run the verified pipeline on dev procedures. Expect degradation; attribute it per stage:
segmentation failure? re-detection failure? unreachable warped pose? **This breakdown is your
motivating result.**

### 🚪 GATE 3
Table II reproduced within a stated tolerance (deviations explained in writing) **and** cloth
failure modes documented per stage.

---

## 8. PHASE 4 — Model 1 complete, Models 2–4 prototyped (Weeks 5–9: Nov 1 – Dec 5)

```mermaid
flowchart TD
    SH["Shared demo encoder<br/>frozen video backbone -> z_demo"]
    SH --> M1["M1 · ACT head<br/>R2 · COMPLETE in 298A"]
    SH --> M2["M2 · Diffusion head<br/>R3 · prototype"]
    DSL["DSL grammar + BiFold parser"] --> M3["M3 · Qwen2.5-VL + LoRA<br/>R4 · prototype"]
    FM["Forward model<br/>1-step + 5-step error"] --> M4["M4 · MPC loop<br/>R5 · prototype"]
    style M1 fill:#d4edda,stroke:#155724,color:#000
```

### 4.1 Model 1 — Demo-conditioned ACT (R2) ← the one that must finish
1. Demo encoder: frozen video backbone → pooled `z_demo`
2. LeRobot ACT backbone; inject `z_demo` as extra conditioning tokens
3. Train on the 2500 episodes, **dev procedures only**
4. Zero-update inference: encode held-out demo → roll out, **no gradients**
5. Built-in ablation: with vs. without demo conditioning

**Done when:** L0 success on *dev* procedures ≥ 80%, measured through the shared harness.

### 4.2 Model 2 — Diffusion prototype (R3)
Reuse Model 1's encoder and conditioning **verbatim** — only the action head changes. Adapt
LeRobot's diffusion policy; do not write a DDPM from scratch.
**Decide up front:** best-of-1 vs best-of-K sampling, and whether K-sampling counts as one trial.
It changes how success rate compares against deterministic models.
**298A done when:** trains, emits valid action sequences, produces a non-degenerate L0 rollout.

### 4.3 Model 3 — Hierarchical prototype (R4)
1. **Write the DSL grammar** — operators, argument types, addressable landmarks.
   *This is your most defensible original contribution; spend real time here.*
2. BiFold language → DSL parser (BiFold ships templated sentences, **not** DSL — this layer is yours)
3. Qwen2.5-VL + LoRA: demo video → ordered subgoals
4. Embodiment grounding: DSL args → robot-frame targets
**298A done when:** grammar frozen, parser runs on BiFold, VLM emits valid DSL for ≥1 dev procedure.

### 4.4 Model 4 — World model prototype (R5)
1. Forward model `(cloth_state, action) → next_state`, predicting **masks/landmarks**, not particles
2. Report 1-step and 5-step prediction error — **this number tells you whether MPC is viable at all**
3. MPC: random shooting or CEM over K candidates, horizon `h`, cost = distance to next
   demo-derived target state
4. Discrepancy detector: predicted vs observed divergence threshold
**298A done when:** forward model trained with a prediction-error curve; MPC loop runs open-loop
on one procedure.

### 4.5 Pre-register predictions (all, Week 9)
Before **any** held-out evaluation, commit `PREDICTIONS.md`: predicted ranking per level and per
perturbation type, with reasoning. Free to do, and it converts *"we tried five things"* into
*"we tested five falsifiable predictions."* Highest-leverage single action for the research framing.

---

## 9. PHASE 5 — 298A close-out (Weeks 9–10: Dec 5–12)

- **L0 fold demonstrated in simulation** — record the video, it's the headline deliverable
- Freeze checkpoints, tag a release
- 298A report: reproduction results, Model 1 numbers, prototype status, **honest statement of what slipped**
- Final deck
- **Scope review with advisor**: bring the GPU-hour re-budget and the GarmentLab / Web-UI de-scopes
  as *your* de-risking proposal — raising it now reads as judgment, in March it reads as slippage

---

## 10. 298B (Jan–May 2027)

| Phase | Weeks | Content |
|---|---|---|
| **6 — Complete M2–M4** | 1–6 | finish diffusion training (extra GPU-hours), full VLM→DSL→skill loop, closed-loop MPC + recovery. **Gate:** all five run end-to-end on dev procedures |
| **7 — Main comparison** | 5–10 | 5 approaches × L0–L3 × 10 trials ≈ **200 episodes**, matched seeds. **First and only time the held-out three are opened** |
| **8 — Perturbations + ablations** | 9–13 | 5 disturbance types × 5 approaches ≈ **250 episodes** · ~9 ablation arms · 3 seeds on stochastic models · paired bootstrap CIs |
| **9 — Analysis + delivery** | 12–16 | failure taxonomy on every trial · reduced hardware demo *if arms exist* · Web UI *if time* · report, paper draft, final demo |

**Total evaluation load: ~600–1,500 simulated episodes.** Automate the runner in Phase 1 or this
will not fit in the semester.

### Perturbation protocol (Phase 8)
Grasp slip · cloth displacement · partial fold reversal · fabric bunching · temporary landmark
occlusion. Same disturbance, same timestep, same initial state for all five models.

---

## 11. Timeline

```mermaid
gantt
    title ZUPA execution timeline
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section 298A
    P0 Unblock                :p0, 2026-10-04, 7d
    P1 Interfaces + Sim       :p1, 2026-10-04, 21d
    P2 Data                   :p2, 2026-10-11, 35d
    P3 DITTO reproduction     :p3, 2026-10-18, 28d
    P4 M1 complete, M2-4 proto:p4, 2026-11-01, 35d
    P5 Close-out              :milestone, p5, 2026-12-05, 7d

    section 298B
    P6 Complete M2-M4         :p6, 2027-01-26, 42d
    P7 Main comparison L0-L3  :p7, 2027-03-01, 35d
    P8 Perturbations/ablations:p8, 2027-03-29, 28d
    P9 Analysis + delivery    :p9, 2027-04-19, 28d
```

---

## 12. Ownership

| Person | Role | Owns |
|---|---|---|
| R1 | Data & perception | FoldDemo-60, Flat'n'Fold ingest, masks, landmarks, contact/stage |
| R2 | Baseline & direct policy | DITTO reproduction, demo encoder, Model 1 |
| R3 | Generative policy | Model 2 diffusion, sampling, feasibility filtering |
| R4 | Hierarchical reasoning | DSL grammar, BiFold parser, VLM+LoRA, skill library |
| R5 | Model-based control & eval | Forward model, MPC/recovery, harness, statistics, taxonomy |

Rotating weekly integration owner merges to `main` and runs the smoke test.

---

## 13. Weekly rhythm

| When | What |
|---|---|
| Mon | 30-min standup — blockers only |
| Wed | Integration owner merges to `main`, runs smoke test |
| Fri | Each owner posts one plot or one number to the board |
| Biweekly | Cycle close — what moved, what's at risk |

---

## 14. Risks and chosen mitigations

| # | Risk | Mitigation (already decided) |
|---|---|---|
| 1 | **Interface drift** between the five models destroys comparability | Phase 1 data contract + Gate 1 smoke test; no model code before `schema.py` merges |
| 2 | **Hardware never arrives** | Resolved Week 1. Plan sim-only; hardware is a stretch demo, not a core condition |
| 3 | **R3 solo on the heaviest build** | Pair R2 with R3 from Week 5; Model 2 reuses Model 1's encoder so the interface is shared by construction |
| 4 | **GPU budget** — 400 h predates diffusion + MPC | Instrument hours from day one; separate line items for diffusion training and MPC rollout evaluation |
| 5 | **Success function disagrees with human judgment** | Validate against 30 hand-labelled episodes before any data collection |
| 6 | **IRB/consent delay blocks FoldDemo-60** | Start paperwork Week 2; fall back to Flat'n'Fold + VR-Folding as one-shot demo sources |

---

## 15. Open items as of 4 Oct 2026

- [ ] GitHub repository created
- [ ] Linear board created, instructor + ISA added as admins
- [ ] Section and Topic numbers
- [ ] The Imitator Game citation resolved (listed as 2024; arXiv 2608.22301 reads 2026)
- [ ] Dataset licenses confirmed from each repository's LICENSE file
- [ ] Flat'n'Fold access request fulfilled
- [ ] Hardware go/no-go in writing
- [ ] Team-size question (template says four members; team is five)
