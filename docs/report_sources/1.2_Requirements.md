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
