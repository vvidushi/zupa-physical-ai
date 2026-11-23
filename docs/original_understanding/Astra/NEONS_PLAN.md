# Neon's Plan — ZUPA Complete Execution, Cloud Data Warehouse & Wrap-Up Blueprint

**Project:** ZUPA — Zero-Update Procedure Acquisition (*Learning Unseen Manipulation Procedures from a Single Human Video*)
**Team 4 (SJSU DATA 298A/298B):** Shreya Akotiya · Sujith Dugyala · Liza Bharatkumar Lad · Vidushi Verma · Zoheb Waghu
**Prepared:** November 19, 2026
**Scope:** End-to-end execution plan for 5 students with 1 full semester remaining (298A close-out Dec 2026 + 298B Spring 2027), including lab resources (GPU Lab, Twin Lab, college robot arms), Isaac Sim decision framework, and a non-DuckDB Cloud Data Warehouse architecture comparing AWS vs. Azure.

---

## 1. Current Project Snapshot (Ground Truth as of Nov 19, 2026)

### Core Premise
A robot watches **exactly one** human demonstration video of an unseen garment-folding procedure and executes it with **completely frozen weights** (no gradient updates, fine-tuning, or adapter fit at test time). Five conditions share one data contract (`zupa/interfaces/schema.py`), simulator (`zupa/envs/`), action bounds, seeds, and evaluation harness (`zupa/eval/`), so **policy representation is the only free variable**:

1. **Baseline — DITTO** (Sujith): Training-free geometric trajectory transfer.
2. **Model 1 — Demo-Conditioned ACT** (Vidushi): Frozen ResNet-18 demo/obs encoder + 16-step action chunks.
3. **Model 2 — Demo-Conditioned Diffusion Policy** (Vidushi): Reuses M1's frozen encoder verbatim + DDPM/DDIM denoising action head.
4. **Model 3 — Hierarchical VLM → Subgoal DSL → Skills + Verifier** (Zoheb): Qwen2.5-VL-7B + LoRA emitting typed DSL subgoals over 12 landmarks executed by 4 skills (`grasp`, `fold`, `smooth`, `release`) with confidence-aware verification *(main novel contribution)*.
5. **Model 4 — Cloth World Model + MPC** (Sujith): Learned cloth dynamics forward model + closed-loop CEM/MPC replanning for disturbance recovery.

### Component Status Summary
| Component | Current Status | Verified Evidence | Open Gaps / Blockers |
|---|---|---|---|
| **Data Contract & Splits** (`zupa/interfaces/`, `configs/splits.yaml`) | Mostly done | 12 frozen landmarks, 11-frame demos, 16-step chunks, 7-D action limits (`0.05 m`, `0.15 rad`), `HeldOutLeakError`, `load_dsl_pairs()`. | `frozen_on`/`frozen_by` still `null`; `load_demo()` and `load_episodes()` still `NotImplementedError`. |
| **Simulator** (`zupa/envs/`) | Partial | Unified `ClothEnv` works on CPU `grid` (7 dev procs, L0–L3, 5 perturbations). `SoftGymClothSim` verified on RunPod GPU (3,185 particles). | `SoftGymClothSim` supports **rectangular cloth (towel, napkin) only**; T-shirt/pants/long-sleeve raise `NotImplementedError`. |
| **Eval Harness & Success Rule** (`zupa/eval/`) | Harness done; **rule failing gate** | Gate 1 passed (1,008 matched trials: scripted 100% unperturbed / 0% displacement; random 0% all). | **`298-77` blocker:** Human agreement must be **≥90%**. Round 1: 65.2% abs / 87.0% aligned (`n=23`). Round 2: **57.1% abs / 67.9% aligned (`n=28`)**. `harness.py` still uses unaligned `success()`. |
| **Data Pipeline** (`zupa/pipeline/`) | Working (T-shirt pilot) | Docker streaming pipeline loaded **1,234 / 1,240** T-shirt episodes (812 MB, 6 quarantined, 99.5% pass): 990 VR-Folding, 144 Flat'n'Fold human, 80 sim, 20 AgileX. | Currently DuckDB-based & T-shirt-scoped. Flat'n'Fold robot subset (134 folders; 130 flagged `bad_pose_rows`) not loaded. `ingest_softgym.py` & `ingest_folddemo60.py` are stubs. |
| **SoftGym 2.5k & FoldDemo-60** | Behind plan | 140 CPU grid episodes + 10 SoftGym towel/napkin episodes. FoldDemo-60 IRB reported approved (Nov 2). | ~2,500 SoftGym dev episodes not generated; FoldDemo-60 recording not started; IRB docs/consents not yet recorded in repo. |
| **Perception** (`zupa/perception/`) | Classical pilot only | Background-diff mask + bbox landmark heuristic (sim IoU 0.98 flat / 0.95 folded; 35 px median error). | No learned perception model; no hand-labeled real Flat'n'Fold masks/landmarks to measure real-world IoU/PCK. |
| **DITTO Baseline** (Sujith) | Partial / First results | Table II (`298-66`): 47/47 eps, medians match paper (`0.250 rad / 0.047 m` vs `0.223 / 0.039`), means ~2× higher (unresolved). Flat'n'Fold 2-hand (`298-81`, 6 takes, 72 grid scenes): 2.7 cm median path error, **7% (5/72)** fold success. | `zupa/models/ditto/policy.py` is still `NotImplementedError`; not yet wired into shared 1-gripper harness. |
| **Model 1 — ACT** (Vidushi) | Small-scale proof passing | `298-83`: 10 SoftGym eps overfit to L1 `0.000978`. `298-84`: Frozen SoftGym rollouts succeed **only** with correct demo (napkin IoU 0.845 / 2.1 cm; towel IoU 0.901 / 3.0 cm); wrong/absent demos fail (IoU 0.51–0.59). | LeRobot ACT lives in `wrk_2/` rather than `zupa/models/m1_act/`; trained on only 10 eps of 2 procedures so far. |
| **Model 3 — Hierarchical** (Zoheb) | Strong scaffold | Typed DSL AST + 4 skills + BiFold parser (**91.9%** on 37-sentence proxy corpus) + `HierarchicalDSLPolicy` + `train_m3_lora.py --dry-run`. | Grammar not frozen; vision frames not wired into `VLMSubgoalEmitter`/`train_m3_lora.py`; Qwen2.5-VL LoRA not trained; verifier not implemented; `configs/models/m3_hier.yaml` is TODO. |
| **Models 2 & 4** | Not started | Architecture & eval plans documented in Workbook 2. | `m2_diffusion/policy.py` and `m4_wm/policy.py` are `NotImplementedError`; configs are TODO. |
| **Repo Housekeeping** | Needs sync | `shreya` branch (`0129f1f`, Nov 11) has latest merged PRs #18–#23 + `298-77` + garment/seed split. | `main` is behind `shreya`; `docs/PREDICTIONS.md` is blank. |

---

## 2. End-to-End Project Flow & Dataset Map

```text
OFFLINE (Weight updates allowed — Development procedures ONLY)
───────────────────────────────────────────────────────────────────────────────
  [Flat'n'Fold + labeled real GT]        ──► Perception (SAM2 mask + 12 landmarks)
  [SoftGym scripted experts (~2,500 eps)]──► Paired (Demo, Obs, Action) in Cloud WH
  [FoldDemo-60 (7 dev procs, 42 videos)] ──► Real human demo conditioning / eval
  [VR-Folding (990 T-shirt meshes)]      ──► Cloth dynamics pretraining (Model 4)
  [BiFold (language + video clips)]      ──► Qwen2.5-VL LoRA fine-tuning (Model 3)
  [AgileX (20 bimanual robot eps)]       ──► Real-robot reference / EDA

      ▼ Train & Freeze (SHA-256 hashes logged; held-out bucket sealed) ▼

INFERENCE TIME (Zero weight updates — 1 unseen video from FoldDemo-60)
───────────────────────────────────────────────────────────────────────────────
  Input: 1 Human Demo Video (11 frames) + Live RGB-D (cam_top)
         │
         ├──► [Baseline] DITTO-adapted   : Landmark RANSAC alignment → warp trajectory
         ├──► [Model 1]  ACT             : Frozen DemoEncoder → 16-step action chunks
         ├──► [Model 2]  Diffusion Policy: Same frozen DemoEncoder → DDIM action chunks
         ├──► [Model 3]  VLM → DSL → Sk. : Qwen2.5-VL → DSL subgoals → 4 skills + Verifier
         └──► [Model 4]  World Model+MPC : Forward cloth model → CEM/MPC to demo targets
         │
         ▼ Action Governor (bounds + reachability + hardware E-stop)
  [Backend 1: SoftGym GPU Sim] ──► Shared Eval Harness (L0–L3 + 5 Perturbations) ──► Cloud WH
  [Backend 2: College Lab Arm] ──► Physical Sim-to-Real / Zero-Shot Demo (20–30 runs)
```

### Complete Dataset Audit: Do You Need All Datasets?

**Short answer: NO.** Nine datasets are mentioned across the Proposal, Workbook 1, Workbook 2, and codebase, but **only 4 are actually required** for your core 5-model zero-update research (+ your own college-arm rollouts for physical validation). Pruning the rest saves weeks of wasted engineering and keeps your cloud warehouse compact.

| # | Dataset | Priority | Used By | Why It Is Needed (or Not) | Action Plan for Final Semester |
|---|---|---|---|---|---|
| **1** | **SoftGym Dev Episodes (~2,500 eps)** | **REQUIRED (Core #1)** | M1 ACT, M2 Diffusion, M4 World Model, All 5 Eval | The **only** source with paired `(Demo, RGB-D, Mask, 12 Landmarks, 7-D EE Actions)` in your shared env. Without it, M1/M2/M4 cannot train and the 5-way L0–L3 benchmark cannot run. | **Build in Wk 1–2** on SJSU GPU Lab (dev procedures only); upload to Azure `silver/softgym_dev/`. |
| **2** | **FoldDemo-60 (60 team human videos)** | **REQUIRED (Core #2)** | All 5 models (inference demo), Real Arm | Delivers the core thesis claim (`FR-1`, `DR-1`): **1 unseen human video** across 7 dev + **3 sealed held-out procedures** matching your camera geometry. External datasets lack clean 7/3 procedure splits. | **Record in Wk 1–2** (IRB approved Nov 2; ~3 hrs filming on fixed 3-cam rig). Dev (42) → `zupa-datalake`; Held-out (18) → `zupa-sealed-test`. |
| **3** | **BiFold (language + folding clips)** | **REQUIRED (for Model 3)** | M3 Hierarchical (Qwen2.5-VL LoRA) | Supervises M3's `video/text → DSL` translator so Qwen2.5-VL generalizes to unseen L3 procedures instead of memorizing 7 dev procedures. | **Ingest real corpus in Wk 1–2** (`scripts/ingest_bifold.py` → `fact_dsl_pairs`), supplemented with dev SoftGym/FoldDemo-60 video→DSL pairs. |
| **4** | **DITTO Rigid-Object Data (47 eps)** | **REQUIRED — DONE** | Baseline DITTO (`AI-3` / Gate 3) | Proves DITTO was faithfully implemented on rigid objects (Table II) before showing it fails on cloth. | **Already complete** (47/47 eps on RTX 5080, PR #19). Keep on Sujith's local/HPC archive only—**do NOT upload to Cloud Warehouse**. |
| **5** | **College Lab Arm Rollouts (20–100 eps)** | **REQUIRED FOR PHYSICAL DEMO** | Real-arm eval (DITTO, M3, optional M1) | Proves zero-update transfer on actual physical hardware in your defense (20–30 eval runs + optional 50–100 dev teleop eps if testing M1 physically). | **Collect in Wks 6 & 12** in college robotics lab; store in `bronze/real_arm_raw/` + `fact_trials` (`backend='real_arm'`). |
| **6** | **Flat'n'Fold (Human T-shirt: 144 eps)** | **OPTIONAL / TRIMMED** | Perception QA, DITTO cloth test | No ground-truth masks or 12-landmarks shipped, and 130/134 robot folders have `bad_pose_rows`. You already have the 144 clean human takes loaded. | **Freeze at the 144 loaded human episodes.** Hand-label ~50 frames for real perception IoU/PCK (`AI-1`/`AI-2`). **DROP the 134 broken robot folders and remaining ~1.7 TB.** |
| **7** | **VR-Folding (990 T-shirt eps)** | **OPTIONAL (Freeze as-is)** | M4 World Model (optional pretraining) | **No RGB camera frames** in full release (3D meshes + grasp vertices only)—cannot train M1, M2, M3, or RGB perception. M4 can train directly on SoftGym. | **Keep the 990 already-loaded `.npz` episodes** for optional M4 cloth-dynamics pretraining. **Do NOT download the remaining 8,700+ videos or render meshes.** |
| **8** | **AgileX Tian Fold Cloth (20 eps)** | **NOT NEEDED (Drop from training)** | Archive / Workbook 2 EDA only | Only 20 episodes, locked in 14-D ARX5 joint space with no published kinematics to convert to 7-D EE actions. Cannot train any of your 5 models. | **Spend 0 more hours.** Keep the 20 already-loaded rows tagged `action_space='joint_14d'` for Workbook 2 lineage only. |
| **9** | **IG-10K (*The Imitator Game*) & ClothesNet/GarmentLab** | **DROP (Not Ingested)** | Protocol definition only (`DR-9`) | `IG-10K` is strictly an **evaluation protocol** (L0–L3 ladder), prohibited from training (`DR-9`). ClothesNet/GarmentLab are tied to Isaac Sim (de-scoped). | **Do NOT download or ingest** into the warehouse. |

**Bottom line for your Warehouse & Team:** Focus 95% of your remaining data engineering on **4 live data streams**: **(1) SoftGym ~2,500 dev episodes, (2) FoldDemo-60, (3) BiFold DSL + clips, and (4) College Lab Arm rollouts** (plus ~50 hand-labeled frames from your already-loaded Flat'n'Fold human subset for perception accuracy metrics). Keep already-loaded VR-Folding (990) & AgileX (20) frozen as archival/optional Silver tables with zero extra engineering time.

---

## 3. Strategic Lab Decisions: Isaac Sim, Twin Lab, GPU Lab & College Arms

### A. Do You Need Isaac Sim / GarmentLab?
**Decision: NO for the core 5-model cloth benchmark. Stick with SoftGym/PyFlex for the primary benchmark, and use Twin Lab / Isaac ONLY for robot-arm kinematics & safety validation (or a strict 5-day gate).**

- **Why NOT migrate the core benchmark to Isaac Sim:**
  - SoftGym/PyFlex is already verified on GPU (`wrk_2/rollouts_298_84/` achieved 0.85–0.90 IoU on frozen ACT rollouts).
  - Bringing up Isaac Sim / GarmentLab cloth physics, stabilizing PhysX deformables, wrapping `ClothEnv`, and running ~1,200 headless matched trials routinely takes **4–8 weeks**—with 1 semester left, a simulator rewrite risks failing to finish evaluation.
- **Smart way to use the Twin Lab:**
  - If the SJSU Twin Lab already has an existing **URDF / MoveIt / Isaac digital twin for the college lab robot arms**, use it to validate **workspace reachability, inverse kinematics, collision boundaries, and the Action Governor** before powering the physical arms.
  - **5-Day Gate Rule (Week 1 of 298B only):** Only consider non-rectangular GPU cloth simulation (adding T-shirt meshes to SoftGym `ClothFlatten` or running a pre-installed GarmentLab container in Twin Lab) on a hard 5-day timebox. If a valid `zupa.interfaces.Obs` does not step cleanly by Friday of Week 1, **abort immediately and run the core GPU benchmark on SoftGym rectangular cloth procedures** (7 dev towel/napkin procedures + 3 unseen multi-step fold compositions, matching `docs/ref/ZUPA_Two_Semester_Plan_Tabular.md` §1).

### B. How to Use the GPU Lab
- Run all heavy compute on the **free SJSU GPU Lab / HPC cluster** (~400–800 GPU-hours = **$0**): SoftGym ~2,500-episode generation, M1 ACT (3 seeds), M2 Diffusion (3 seeds), M3 Qwen2.5-VL-7B LoRA (~15 GB VRAM, fits on one 24 GB GPU), M4 World Model training, and the ~1,200-trial evaluation matrix.
- Formalize the **Python 3.10 (SoftGym) ↔ Python 3.12 (LeRobot/Qwen/Diffusers) subprocess JSON IPC bridge** already proven in `wrk_2/run_298_84_rollouts.py` inside `zupa/` so dependency conflicts never stall anyone.
- Sync each dataset release **once** to SJSU HPC local scratch (`/scratch/zupa/`) so training loops read at local NVMe speed and never waste cloud egress.

### C. How to Use the College Lab Robot Arms
- **Role in the thesis:** Simulation is the **primary statistical benchmark** (5 conditions × L0–L3 × 5 perturbations). The college lab arms are a **separate physical validation & defense demo** (20–30 supervised runs, reported separately from sim).
- **Week 1 Audit:** Confirm exact arm model(s), 1-arm vs. 2-arm setup, Python/ROS2 Cartesian end-effector API, workspace dimensions, E-stop, and overhead top-down RGB-D camera (RealSense D435/D455 matching `cam_top`).
- **Highest-ROI physical deployment (Zero-Update Win):**
  1. Deploy **Model 3 (VLM → DSL → Skills + Verifier)** vs. **DITTO Baseline** on the college arm first. Because Model 3 emits cross-embodiment landmark subgoals (`grasp(corner_TL) → fold(corner_TL -> corner_BR) → release`) grounded via top-down RealSense + SAM2/keypoints + Cartesian pick-and-place primitives, it **transfers zero-shot from a real FoldDemo-60 human video to any lab arm** without needing thousands of real teleop episodes.
  2. Optionally deploy **Model 1 (ACT)** using sim-to-real (domain-invariant mask/landmark conditioning + Cartesian EE deltas) or 50–100 dev-only teleop episodes on the lab arm.
  3. **Defense demo:** Show **1 familiar fold + 1 never-seen fold** watched once from a human video and executed by **DITTO vs. Model 3 (and/or M1 ACT)**, plus one injected perturbation recovery.

---

## 4. Five Critical Technical Decisions to Lock First

1. **Close the Human-Video → Sim/Robot Domain Gap (for M1, M2, M4):**
   - `DemoEncoder` currently takes raw sim RGB. Feeding raw human video from FoldDemo-60 into a sim-RGB-only encoder will fail due to visual domain shift.
   - **Fix:** Feed `DemoEncoder` **domain-invariant perception channels** (segmented garment mask + 12-landmark heatmap from perception), and/or pair FoldDemo-60 dev human videos with SoftGym dev rollouts during offline training.
2. **Pass the Success-Rule Gate (`298-77`, ≥90% human agreement):**
   - Round 2 pose-aligned agreement is **67.9%**. Audit the 9 disagreements in `data/labels/success_labels_r2.json`, combine fold-area ratio + aligned IoU + trimmed/median landmark error, validate **≥90%** on a fresh blind 30-episode set, and wire it into `zupa/eval/harness.py`.
3. **Lock Garment Scope & 1-Gripper vs. 2-Gripper Contract:**
   - Every condition in the main 5-way comparison—**including DITTO**—must use the exact same gripper count and garment suite (recommended: 1-gripper SoftGym towel/napkin procedures for clean sim + single/dual lab-arm parity, unless Week 1's 5-day gate cleanly adds bimanual/T-shirt physics).
4. **Unify `zupa/` vs. `wrk_2/` and Implement Loaders:**
   - Merge `shreya` → `main`. Move LeRobot ACT from `wrk_2/` into `zupa/models/m1_act/`. Implement `load_demo()`, `load_episodes()`, and `load_dsl_pairs()` in `zupa/interfaces/loaders.py` backed by the Cloud Warehouse + local SHA-256 cache. Fill `frozen_on`/`frozen_by` in `configs/splits.yaml`.
5. **Commit `docs/PREDICTIONS.md` Before Opening Held-Out Procedures:**
   - Pre-register predicted L0–L3 rankings, perturbation rankings, and falsification conditions before Week 10.

---

## 5. Immediate DATA 298A Wrap-Up (Nov 19 → Dec 8, 2026)

Do **not** start Isaac, Model 2, or Model 4 before Dec 8. Close out 298A cleanly for **Dec 7 (report/slides)** and **Dec 8 (live demo)**:

| Owner | Required Deliverables by Dec 1 (Draft) / Dec 7–8 (Final) |
|---|---|
| **Vidushi (D)** | Scale M1 ACT from 10 → **~200–500 SoftGym dev episodes** on GPU Lab; report L0 success + correct/wrong/absent demo ablation via `zupa/eval/harness.py`; record the **headline L0 fold video**. |
| **Shreya (B)** | Resolve `298-77` success rule to ≥90% agreement; merge `shreya` → `main`; audit exact college lab arm & camera specs for Spring; package Docker pipeline + Gate 1 harness. |
| **Sujith (C)** | Wire `zupa/models/ditto/policy.py` into the shared harness on matched dev scenes for an apples-to-apples **DITTO vs. M1** 298A table; contact DITTO authors on Table II mean/median gap. |
| **Zoheb (E)** | Freeze DSL grammar v0 (`zupa/models/m3_hier/dsl.py`), run `ingest_bifold.py` on real BiFold text, wire demo frames into `VLMSubgoalEmitter` / `train_m3_lora.py`, show valid DSL on ≥1 dev procedure. |
| **Liza (A)** | Record an initial **consented FoldDemo-60 pilot** (2–3 dev procs × 6 takes) + hand-label 30–50 real Flat'n'Fold frames (masks + 12 landmarks) to report real-world perception IoU/PCK. |

---

## 6. Complete 15-Week Master Plan for Final Semester (DATA 298B, Spring 2027)

### Team Ownership Split (5 People)
| Owner | Stream | Primary 298B Accountability |
|---|---|---|
| **Liza (A)** | Data & Perception | Complete FoldDemo-60, learned perception stack (SAM2 + keypoint detector), real-camera calibration, blinded failure labeling |
| **Shreya (B)** | Sim, Eval & Lab Arms | Automated GPU Lab eval harness, Action Governor + `zupa/envs/real_arm_env.py`, Cloud Warehouse schema/governance, bootstrap CIs & McNemar stats |
| **Sujith (C)** | Baseline & Model 4 | Finalize **DITTO** in shared harness; build & train **Model 4 (Cloth World Model + CEM/MPC)** + perturbation recovery analysis |
| **Vidushi (D)** | Models 1 & 2 | Finalize **Model 1 (ACT)** on full dev set (3 seeds); build & train **Model 2 (Diffusion Policy)** reusing M1's frozen encoder verbatim (3 seeds) |
| **Zoheb (E)** | Model 3 & Data Platform | Train **Model 3 (Qwen2.5-VL-7B + LoRA → DSL → 4 skills)** + **Confidence-Aware Verifier** & ablation; Cloud Warehouse ETL + artifact registry |

### Phase-by-Phase Execution Schedule

#### Phase 1 — Platform, Cloud Warehouse, Lab Arms & Data Lock (Weeks 1–2)
- **Lab & Twin Lab Audit (B, A):** Confirm college arm API, top-down RealSense, E-stop, Twin Lab digital-twin IK check; execute the 5-day garment-scope gate.
- **Provision Cloud Warehouse (E, B):** Deploy Azure ADLS Gen2 + Azure SQL Database (Section 7–8 below), including separate `zupa-sealed-test` container, and migrate `zupa/pipeline/` off DuckDB.
- **Complete Datasets (A, B, E):**
  - Record full **FoldDemo-60** (60 consented videos: 7 dev × 6 → `zupa-datalake`, 3 held-out × 6 → `zupa-sealed-test`).
  - Generate **~2,500 SoftGym dev episodes** on GPU Lab (dev procedures only, L0–L2).
  - Ingest real BiFold corpus into `fact_dsl_pairs` and wire `zupa/interfaces/loaders.py` to `v_dev_trainable`.
- **Perception Upgrade (A):** Replace heuristic bbox detector with **SAM 2** (target mask IoU ≥ 0.85) + learned 12-landmark head trained on SoftGym + labeled Flat'n'Fold/FoldDemo-60 dev frames (target error ≤ 5% garment diagonal).
- **Gate (End of Wk 2):** ~2,500 SoftGym eps + FoldDemo-60 in Cloud Warehouse, `v_leakage_audit` = 0 rows, ≥90% success rule merged, lab arm executes safe Cartesian moves (no cloth yet).

#### Phase 2 — Build & Train All 5 Conditions in Parallel (Weeks 3–6)
- **Baseline — DITTO (C):** Finalize `zupa/models/ditto/policy.py` on FoldDemo-60 dev demos + landmark RANSAC alignment in the shared harness.
- **Model 1 — ACT (D):** Train LeRobot ACT + frozen domain-invariant `DemoEncoder` on all ~2,500 dev episodes (3 seeds); hit ≥80% L0 dev success; run correct/wrong/no-demo ablation.
- **Model 2 — Diffusion Policy (D):** Implement `zupa/models/m2_diffusion/policy.py` (`diffusers` DDPM/DDIM 1-D U-Net + M1's frozen `DemoEncoder` verbatim); fix sampling budget (K=1 vs. K=4 governor-filtered); train 3 seeds.
- **Model 3 — Hierarchical VLM → DSL → Skills + Verifier (E):** Wire vision frames into `train_m3_lora.py` & `VLMSubgoalEmitter`; LoRA fine-tune **Qwen2.5-VL-7B** on GPU Lab (~15 GB VRAM); implement the **Confidence-Aware Verifier** (`continue` / `re-observe` / `retry` / `stop`) with `--no-verifier` ablation toggle.
- **Model 4 — Cloth World Model + MPC (C):** Implement `zupa/models/m4_wm/policy.py`; train compact landmark+mask forward dynamics model on SoftGym (+ VR-Folding pretraining); verify 1-step & 5-step prediction error beats persistence baseline by **Week 4**; build CEM/MPC optimizing toward perception-extracted demo subgoal states (never evaluator truth!).
- **Real-Arm Commissioning (B, A):** Calibrate `T_base_cam`, implement `zupa/envs/real_arm_env.py` behind the shared `Action` + Governor contract, verify scripted 1-fold towel execution on college arm.
- **Gate (End of Wk 6):** All 5 conditions run end-to-end on dev procedures through `zupa/eval/harness.py` without crashes; scripted towel fold works on college arm.

#### Phase 3 — Integration, Dev Pilots & Hard Freeze (Weeks 7–9)
- **Dev Pilots (All, Wks 7–8):** Run matched L0–L2 + perturbation dev pilots across all 5 methods; profile per-trial runtime; close perception/human-to-sim domain gaps; verify pre/post weight SHA-256 hash checks in `fact_trials`.
- **Select Physical Methods (All, Wk 8):** Select 2–3 frozen models for the college arm (recommended: **DITTO + Model 3**, plus **Model 1** if ready) strictly from dev results.
- **Hard Freeze (End of Wk 9 — Non-Negotiable):**
  - Register all frozen checkpoints, DSL grammar, prompts, MPC hyperparameters, and SHA-256 hashes in `dim_models`.
  - **Commit `docs/PREDICTIONS.md`** before touching held-out data.
  - Zero hyperparameter, prompt, or model tuning after freeze.

#### Phase 4 — Sealed Final Simulation Benchmark & Real-Arm Study (Weeks 10–12)
- **Main Simulation Benchmark on GPU Lab (Wks 10–11; B coordinates, C/D/E execute):**
  - **Unlock `zupa-sealed-test` for the first and only time.**
  - **L0–L3 Grid:** 5 conditions × 4 levels × 10 matched trials/level (× 3 seeds for stochastic models where compute allows) ≈ **600–1,200 trials**.
  - **Perturbation Grid:** 5 conditions × 5 disturbances (grasp slip, cloth displacement, partial fold reversal, fabric bunching, landmark occlusion) × 10 matched trials = **250 trials**.
  - **Ablations:** M1/M2 demo conditioning (correct/wrong/none); **M3 verifier-on vs. verifier-off** (matched budget); M4 open-loop vs. closed-loop MPC.
  - Every `TrialRecord` writes directly into `fact_trials` + trace videos to `gold/eval_traces/`.
- **Physical College-Arm Validation (Wk 12; B + A operate, C/D/E diagnose):**
  - **20–30 supervised trials:** 2–3 frozen models × 1 familiar fold + 1 unseen held-out fold × 5 trials + perturbation demo.
  - Log all attempts, RGB-D videos, E-stop/human interventions, and success scores in `fact_trials` with `backend='real_arm'`.

#### Phase 5 — Analysis, Failure Taxonomy & Thesis Delivery (Weeks 13–15)
- **Statistics (B + All, Wk 13):** 95% paired bootstrap CIs, pairwise **McNemar's test** vs. DITTO and across M1–M4, IoU / landmark error / step count / wall-time tables, and pre-registered prediction scorecard directly from SQL views.
- **Failure Taxonomy (A leads blinded labeling + E/C, Wks 13–14):** Categorize every failed/partial trial by trigger, stage, garment/level, and recovery outcome in `fact_trials`.
- **Report, Artifact Archive & Defense (All, Wks 14–15):** Final thesis/report + conference paper draft, tagged GitHub release, frozen checkpoints, FoldDemo-60 documentation/consent audit, and edited sim + college-arm demo videos (with full backup recordings for live defense).

---

## 7. Complete Cloud Data Warehouse Design (NO DuckDB)

### Why a 2-Tier Cloud Warehouse (Object Storage + Managed Cloud SQL)?
Multimodal robotics tensors (`.mp4`, `.npz`, 3D meshes, `.pt` checkpoints) belong in cheap **Cloud Object Storage**, while structured metadata, splits, lineage, quality gates, model hashes, and matched trial results belong in a **Managed Cloud SQL Warehouse** supporting true multi-writer ACID transactions across 5 students and parallel GPU Lab jobs—with **zero DuckDB**.

### Active Storage Footprint (~50–120 GB Total — NOT 2 TB)
Raw external archives stay upstream (Flat'n'Fold on OneDrive, VR-Folding & AgileX on Hugging Face) and are streamed via `zupa/pipeline/remote_zip.py`. Only owned raw data and processed Silver/Gold artifacts live in your cloud storage:

| Zone / Asset | Contents | Estimated Size |
|---|---|---:|
| **Bronze (`zupa-datalake/bronze/`)** | FoldDemo-60 dev (42 raw 3-cam vids), hand-labeled perception GT, college-arm raw RGB-D/logs | 20–40 GB |
| **Sealed (`zupa-sealed-test/`)** | FoldDemo-60 held-out (18 raw vids), private `FoldTemplate` targets, IRB consent ledger *(Evaluator-only IAM)* | 10–20 GB |
| **Silver (`zupa-datalake/silver/`)** | ~2,500 SoftGym dev `.npz`, 42 FoldDemo-60 dev `.npz`, 144 Flat'n'Fold human `.npz`, 990 VR-Folding `.npz`, 20 AgileX `.npz`, BiFold DSL `.jsonl` + frames | 15–35 GB |
| **Gold (`zupa-datalake/gold/`)** | Frozen model checkpoints / LoRA adapters *(never store 15 GB base Qwen weights)*, eval rollout MP4s/traces | 10–25 GB |
| **Managed SQL Warehouse** | All relational dimension, fact, and operational tables | < 1 GB |
| **TOTAL** | | **~55–120 GB** |

### Raw-to-Warehouse Ingestion Matrix
| Dataset | Priority | Source | Validation Rules (≥90% Gate) | Silver Format | Split Policy | Target SQL Tables |
|---|---|---|---|---|---|---|
| **SoftGym (~2,500 eps)** | **REQUIRED** | GPU Lab `zupa.envs` | Finite, `‖d_pos‖ ≤ 0.05 m`, `<200` steps, non-empty mask, fold-area within `±15%` procedure median | `silver/softgym_dev/*.npz` (7-D EE + 16 chunks) | By scene seed (80/20 train/val; 0 held-out) | `fact_episodes`, `fact_training_pairs` |
| **FoldDemo-60 (60 vids)** | **REQUIRED** | Team 3-cam rig (IRB) | `consent_id IS NOT NULL`, decode OK, `≤1%` dropped frames, 11 frames + masks/landmarks | Dev → `silver/folddemo60_dev/`; Held-out → `zupa-sealed-test/` | By procedure (7 dev / 3 sealed held-out) | `fact_episodes`, `fact_training_pairs` |
| **BiFold** | **REQUIRED (M3)** | GitHub/HF | Sentence → ZUPA DSL parser (`≥90%` valid or explicit reject) + clip frames | `silver/bifold_dsl/*.jsonl` + frame crops | By episode ID (80/20 train/val) | `fact_dsl_pairs` |
| **College Lab Arm** | **REQUIRED (Demo)** | Lab workcell | E-stop signed, calibrated `T_base_cam`, governor checked | `bronze/real_arm_raw/` + `silver/real_arm/*.npz` | Separate `backend='real_arm'` | `fact_episodes`, `fact_trials` |
| **Flat'n'Fold (144 Human)** | **OPTIONAL (Trimmed)** | OneDrive (already loaded) | ≥11 steps, finite 2-hand tracker, ≥1 grasp, `≤5%` steps `>25 cm` jump *(drop 134 broken robot folders)* | `silver/flatnfold_human/*.npz` + ~50 labeled `bronze/perception_gt/` frames | By named garment (`garments.py`: 60/20/20) | `fact_episodes`, `fact_perception_eval` |
| **VR-Folding (990 eps)** | **OPTIONAL (Frozen)** | HF (already loaded) | Finite cloth mesh, ≥1 grasp vertex, ≥11 frames; HTTP 429 deferred *(do not expand further)* | `silver/vrfolding/*.npz` (`has_rgb=FALSE, has_mesh=TRUE`) | By cloth instance ID (70/15/15) | `fact_episodes` |
| **AgileX (20 eps)** | **ARCHIVE ONLY** | HF (already loaded) | Finite 14-D joints, non-zero motion, 3 AV1 cams decoded *(0 further work; not used in 7-D training)* | `silver/agilex/*.npz` (`action_space='joint_14d'`) | By episode ID (excluded from 7-D loaders) | `fact_episodes` |
| **DITTO Rigid (47 eps)** | **REQUIRED — DONE** | Local / HPC only | Already reproduced (47/47 eps, PR #19) — **not uploaded to Cloud Warehouse** | Local archive only | Upstream Table II protocol | Results logged in `dim_models` / report |
| **IG-10K / ClothesNet** | **DROP** | N/A | `IG-10K` is evaluation **protocol only** (`DR-9`); ClothesNet dropped with Isaac | **Not ingested** | N/A | None |

### Relational Star / Galaxy Schema (SQL DDL Blueprint)

- **Dimensions:**
  - `dim_sources (source_id PK, name, license, upstream_url, default_action_space, acquired_date, source_checksum)`
  - `dim_procedures (procedure_id PK, garment_type, split_policy CHECK IN ('dev','heldout'), nominal_folds, is_sealed, frozen_on)`
  - `dim_models (model_id PK, condition CHECK IN ('ditto','m1_act','m2_diffusion','m3_hier','m4_wm'), version_tag, train_seed, train_release_ver, encoder_sha256, weights_sha256, dsl_version, gpu_hours, peak_vram_gb, frozen_at, artifact_uri)`
- **Fact Tables:**
  - `fact_episodes (record_id PK, source_id FK, procedure_id FK, garment_id, level, scene_seed, n_actions, step_hz, action_space, has_rgb, has_depth, has_masks, has_landmarks, has_mesh, area_ratio, consent_id, split_group, split, storage_uri, file_bytes, sha256, run_id FK, loaded_at)`
    - *Constraint:* `CHECK (source_id != 'folddemo60' OR consent_id IS NOT NULL)` (enforces DR-2)
  - `fact_training_pairs (pair_id PK, release_ver, demo_record_id FK, rollout_record_id FK, procedure_id FK, split CHECK IN ('train','val'), sampling_weight)`
  - `fact_dsl_pairs (pair_id PK, source_id FK, segment_id, raw_sentence, dsl_program_text, dsl_version, parse_status, reject_reason, split, frames_uri)`
  - `fact_perception_eval (eval_id PK, perception_ver, source_id FK, record_id FK, frame_idx, mask_iou, landmark_err_diag, visible_fraction, evaluated_at)`
  - `fact_trials (trial_id PK, eval_run_id, model_id FK, backend, procedure_id FK, level, scene_seed, demo_record_id FK, perturbation_kind, perturbation_step, verifier_enabled, pre_weight_sha256, post_weight_sha256, weights_unchanged, success, aligned_iou, aligned_landmark_err_m, action_count, replan_count, regrasp_count, wall_time_s, failure_label, failure_stage, recovery_attempted, recovery_succeeded, trace_uri)`
    - *Constraints:* `UNIQUE (eval_run_id, model_id, backend, procedure_id, level, scene_seed, perturbation_kind, verifier_enabled)` and `CHECK (weights_unchanged = (pre_weight_sha256 = post_weight_sha256))`
- **Operational Tables (migrated from `zupa/pipeline/run.py`):**
  - `ops_pipeline_runs`, `ops_batches`, `ops_stage_log`, `ops_gates`, `ops_quarantine`
- **Mandatory SQL Views:**
  - `v_dev_trainable`: Filters `fact_episodes` strictly to `split_policy = 'dev' AND split IN ('train','val') AND action_space = 'ee_delta_7d'`. Training loaders read **only** from this view.
  - `v_leakage_audit`: Asserts 0 split-group overlaps, 0 held-out rows in `fact_training_pairs`, 0 missing FoldDemo-60 `consent_id`s, and 0 `weights_unchanged = FALSE` trials.
  - `v_thesis_leaderboard` & `v_failure_taxonomy`: Direct SQL aggregations feeding bootstrap CI / McNemar analysis and final tables.

---

## 8. Cheapest Cloud Solution Comparison: AWS vs. Azure (No DuckDB)

Estimated for **~100 GB object storage**, **<1 GB SQL warehouse tables**, **~1,000 queries/month**, **5 students**, with **SJSU GPU Lab handling training & sim compute**:

| Criteria | **Azure — Pick 1 (Recommended)**<br>ADLS Gen2 + **Azure SQL DB (Free/Serverless)** | **Azure — Pick 2**<br>ADLS Gen2 + **Synapse Serverless SQL** | **AWS — Pick 1 (Cheapest AWS)**<br>S3 + Glue Catalog + **Amazon Athena (Iceberg)** | **AWS — Pick 2**<br>S3 + **RDS PostgreSQL (Free Tier)** |
|---|---|---|---|---|
| **Warehouse Engine** | Managed Relational SQL (T-SQL, real FKs, `CHECK` constraints, ACID) | Serverless T-SQL over Parquet/Delta in ADLS Gen2 | Serverless SQL over Apache Iceberg tables in S3 | Managed PostgreSQL (`db.t4g.micro`, real FKs/CHECKs) |
| **Object Storage (100 GB/mo)** | ~$2.00/mo (ADLS Gen2 Hot LRS, West US) | ~$2.00/mo | ~$2.30/mo (S3 Standard, `us-west-2`) | ~$2.30/mo |
| **SQL Warehouse Cost / mo** | **$0/mo** *(Free Offer: 100k vCore-sec/mo + 32 GB, auto-pause)* or ~$5/mo Basic | **~$0.15/mo** ($5/TB scanned) | **~$0.15/mo** ($5/TB scanned; Glue Catalog free ≤1M objects) | **$0/mo** yr 1 Free Tier (750 hr + 20 GB), then ~$15/mo |
| **Egress to SJSU GPU Lab (100 GB/mo)** | **$0/mo** *(first 100 GB/mo free on Azure!)* | **$0/mo** *(first 100 GB/mo free!)* | **~$0–$9 per 100 GB pull** (~$0.09/GB after small free tier) | **~$0–$9 per 100 GB pull** |
| **5-Month Semester Total** | **~$10–$35 total** | **~$11 total** | **~$15–$50 total** *(egress-sensitive)* | **~$15–$50 total** *(yr 1)* |
| **Student Free Credits** | **$100/student/yr, NO credit card** (Azure for Students via `.edu` / GitHub Student Pack) | **$100/student/yr, NO credit card** | Standard Free Tier **requires credit card**; AWS Academy Learner Labs reset/limit IAM | Standard Free Tier **requires credit card** |
| **Team Out-of-Pocket** | **$0** (covered by 1 student's $100 credit, hard spending stop) | **$0** | **$0–$50** (surprise egress/idle risk on card) | **$0–$50** (surprise risk on card) |
| **Multi-Writer Concurrency** | **Excellent** (native ACID via `sqlalchemy`/`pyodbc`) | Moderate (append Parquet shards) | Good batch appends (Iceberg); slow row-by-row | **Excellent** (native ACID via `psycopg2`) |
| **Database-Enforced Constraints** | **Yes** (`FK`, `CHECK`, `UNIQUE`) | No (ETL/view enforced) | No (ETL/view enforced) | **Yes** |

### Verdict: **Choose Azure (ADLS Gen2 + Azure SQL Database Serverless/Basic)**
1. **$0 out-of-pocket & zero credit-card risk:** One student's **Azure for Students** ($100/yr, no card required) covers the entire 5-month semester with ~$65–$90 to spare, while the other 4 teammates retain $400 in unused backup credit.
2. **100 GB/month free egress:** Syncing SoftGym / FoldDemo-60 `.npz` releases to the SJSU GPU Lab costs **$0**.
3. **Hard SQL integrity & concurrency:** Real `FOREIGN KEY` / `CHECK` / `UNIQUE` constraints enforce zero-leakage and consent rules in the database itself, and parallel GPU Lab eval workers can write to `fact_trials` simultaneously without lock errors.
4. *(If your professor explicitly asks for a serverless lakehouse SQL engine over Parquet, swap Azure SQL DB for **Azure Synapse Serverless SQL Pool**—still ~$11 total. Never touch **Synapse Dedicated SQL Pool**, **Fabric F2**, or **AWS Redshift Serverless**.)*

### 1-Week Repo Migration Plan (Off DuckDB → Azure)
1. **Day 1 — Provision:** Create Azure Resource Group (`zupa-rg`, `West US 2/3`), ADLS Gen2 account with containers `zupa-datalake` (team RBAC) and `zupa-sealed-test` (Shreya/evaluator RBAC only), Azure SQL DB (Free Serverless w/ 60-min auto-pause, or Basic 5 DTU), and budget alerts at $25/$50/$80. Confirm IRB storage compliance for raw FoldDemo-60 videos.
2. **Days 2–3 — Swap DB & Storage:** Add `zupa/pipeline/db.py` (`SQLAlchemy` + schema DDL + 3 views) and `zupa/pipeline/storage.py` (`azure-storage-blob` + `$ZUPA_CACHE` read-through cache + SHA-256 verification). Update `zupa/pipeline/batch.py` and `report.py` to use `db.py` instead of `duckdb`.
3. **Days 4–5 — Wire All Sources & Eval:** Add SoftGym (all dev procs), BiFold DSL, and FoldDemo-60 (dev) to `batch.py`; implement `zupa/interfaces/loaders.py` against `v_dev_trainable`; hook `zupa/eval/harness.py` to write `TrialRecord` rows directly into `fact_trials`. Run a 5-episode/source Docker smoke test and verify `SELECT * FROM v_leakage_audit` returns 0 rows.

---

## 9. Final Master's Thesis Wrap-Up Checklist

- [ ] **Zero-update integrity proven:** `weights_unchanged = TRUE` in 100% of `fact_trials`; `zupa-sealed-test` unlocked once at Week 10; `docs/PREDICTIONS.md` committed prior to held-out runs.
- [ ] **All 5 conditions comparable:** DITTO, M1 ACT, M2 Diffusion, M3 VLM→DSL+Verifier, and M4 World Model+MPC run through one shared harness and validated ≥90% human-agreed success metric.
- [ ] **Complete statistical tables:** L0–L3 + 5-perturbation results with 95% paired bootstrap CIs, McNemar's significance tests, demo-conditioning ablations, and M3 verifier-on/off ablation.
- [ ] **Failure taxonomy:** Every failed/partial trial labeled by trigger, stage, garment/level, and recovery outcome.
- [ ] **College robot-arm physical study:** 20–30 supervised runs comparing 2–3 frozen models on 1 familiar + 1 unseen fold (with intervention logs and sim-to-real gap analysis).
- [ ] **Cloud Warehouse & Reproducibility Package:** Clean `main` branch, CI passing (`pytest` + `ruff`), non-DuckDB Azure Cloud Warehouse + monitoring report, frozen checkpoints, FoldDemo-60 release documentation, and edited sim + physical defense demo videos.
