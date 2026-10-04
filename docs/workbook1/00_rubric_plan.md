# Workbook 1 — What we need to produce

**Team 4 · ZUPA · DATA 298A** · 15 points total
Drafted 4 October 2026

---

## 1. Where the points are

Sorted by points at risk, not by rubric order.

| # | Criterion | Pts | Status | Effort |
|---|---|---|---|---|
| — | **Pipeline Demo** (with ISA) | **3.0** | 🔴 barely started | **Engineering — longest lead time** |
| — | **Abstract Presentation** | **2.0** | 🟡 abstract done, deck not started | 8 slides + rehearsal |
| 1.2 | Project Requirements | 1.0 | 🔴 nothing exists in this form | ~3 h writing |
| 2.2 | Development Methodology | 1.0 | 🔴 no lifecycle named | ~2 h writing |
| 2.4 | Resource Requirements **+ costs** | 1.0 | 🔴 no costs anywhere | ~3 h, needs real prices |
| 1.4 | Technology & Solution Survey | 1.0 | 🟡 scattered, no comparison table | ~4 h |
| 1.5 | Literature Survey | 1.0 | 🟡 a list, not a survey | ~4 h |
| 2.1 | Data Management Plan | 1.0 | 🟡 WORKFLOW.md §3 covers most | ~2 h |
| 2.5 | Schedule — Gantt **+ PERT** | 1.0 | 🟡 both exist, need rubric columns | ~2 h |
| 1.1 | Background & Executive Summary | 1.0 | 🟢 proposal + abstract cover it | ~1 h reformat |
| 2.3 | Organization Plan (WBS) | 1.0 | 🟢 WORK_DIVISION.md, needs WBS numbering | ~2 h |
| 1.3 | Project Deliverables | 0.5 | 🟢 proposal §10 | ~30 min |
| — | References | 0.5 | 🟡 APA with errors; rubric wants IEEE | ~2 h |

**Read:** 5 points sit in two items that are mostly *doing*, not writing. The remaining 10 are
documents, and about half of them already exist in some form.

---

## 2. Pipeline Demo — 3 points, start this week

> *"The right data sources were identified and data was successfully extracted and cleaned.
> EDA was performed."*

This is the same gap that pulled Progress Report 1 down: rows 3.3–3.6 of Part A sat at 0–15%.
It costs marks twice if it isn't fixed.

**Three components, all three must be present for full marks.**

### 2.1 Extraction — owner: Liza (A) + Shreya (B)
- VR-Folding is already downloaded (~80 GB per the 09/18 minutes). Use it; do not wait on Flat'n'Fold.
- Decode to fixed resolution and frame rate, write to `data/interim/`
- Record provenance per file: source, checksum, licence, date obtained
- **Evidence to show the ISA:** a manifest with file counts and total duration

### 2.2 Cleaning — owner: Liza (A)
- SAM-based cloth masks (the 09/22 minutes note the flicker problem — temporal smoothing is the fix already identified)
- Drop corrupt and truncated episodes; log how many and why
- Standardise to the `Obs` schema
- **Evidence:** before/after mask overlay figure; a table of episodes in, episodes dropped, reason

### 2.3 EDA — owner: Shreya (B)
A notebook with real distributions. Minimum set:

| Plot | Why it matters to this project |
|---|---|
| Episode length histogram | sets the action-chunk horizon `H` |
| Garment type / procedure counts | shows the 7 dev / 3 held-out split is balanced |
| **Landmark visibility rate per landmark** | self-occlusion is our headline perception failure |
| Mask area over time, per fold stage | shows cloth state actually changes after contact |
| Action magnitude distribution | validates the `MAX_D_POS` / `MAX_D_ROT` clipping limits |
| Missing / corrupt frame rate | data quality claim |

> Tie every plot to a design decision. An EDA that only describes the data scores lower than one
> that justifies a choice the team then made.

**Deliverable:** `notebooks/01_eda.ipynb`, committed, run top to bottom without errors.

---

## 3. Abstract Presentation — 2 points

Template 2: **8 slides, 17 min + 3 min Q&A, all members present.**

| Slide | Content | Source |
|---|---|---|
| 1 | Title, team, roles, GitHub + Linear URLs | WORK_DIVISION.md §2 |
| 2 | Problem and why now | abstract ¶1 |
| 3 | Goal and difficulties — **needs a number, not an adjective** | L0 ≥ 80% criterion |
| 4 | State of the art — 8–12 works **grouped by approach** | §5 below |
| 5 | Baseline — one published result + exact table | DITTO Table II, 0.2226 rad / 0.0387 m |
| 6 | The four models + which is built first + baseline named separately | proposal §4 |
| 7 | Data, licences, what exists end of 298A | abstract + WORKFLOW.md |
| 8 | Repo, Linear, three risks with mitigations, compute budget | WORKFLOW.md §14 |

**Two things to get right:** say explicitly that the baseline is *not* one of the four models,
and answer "we don't know yet" in Q&A where that is the honest answer — the template says so
directly.

---

## 4. 1.2 Project Requirements — 1 point, currently zero

The rubric wants **three separate categories**, each **testable and measurable**. Give every
requirement an ID, a threshold, and a verification method. Illustrative form:

### Functional (what the system does)
| ID | Requirement | Verification |
|---|---|---|
| FR-1 | Accept exactly one RGB-D human demonstration and output a robot action sequence with no weight update for that procedure | `assert_not_heldout` raises on any training-split request |
| FR-2 | Execute on the SO-101 action space within `MAX_D_POS` 0.05 m and `MAX_D_ROT` 0.15 rad per step | harness clipping assertion |
| FR-3 | Detect execution/prediction divergence and trigger a recovery action (Model 4) | injected perturbation trials |

### AI-powered (model behaviour, with thresholds)
| ID | Requirement | Target | Verification |
|---|---|---|---|
| AIR-1 | Garment mask segmentation | IoU ≥ 0.85 on held-out frames | perception eval |
| AIR-2 | Landmark detection across the 12-name vocabulary | PCK ≥ 0.80 | perception eval |
| AIR-3 | Baseline reproduction fidelity | within tolerance of 0.2226 rad / 0.0387 m | DITTO Table II |
| AIR-4 | Best model, L0 task success | ≥ 80% in simulation | eval harness, 10 matched trials |
| AIR-5 | Programmatic success function agreement with human judgement | ≥ 90% on 30 labelled episodes | hand validation |

### Data
| ID | Requirement |
|---|---|
| DR-1 | FoldDemo-60: 60 consented videos, 10 procedures, 7 dev / 3 held-out |
| DR-2 | ~2,500 short-horizon episodes, development procedures only |
| DR-3 | Every external source carries a recorded licence and acquisition date |
| DR-4 | Held-out procedures never enter any training split |

*(Numbers above are placeholders where the team has not yet committed — confirm each before submission.)*

---

## 5. 1.4 vs 1.5 — keep these distinct

The commonest way to lose a mark here is to write the same content twice.

| | 1.4 Technology & Solution Survey | 1.5 Literature Survey |
|---|---|---|
| **Subject** | tools, products, frameworks you could *use* | research papers and their *claims* |
| **Examples** | LeRobot, SoftGym, Isaac Sim/GarmentLab, SAM, Qwen2.5-VL, diffusers, ROS/MoveIt, RunPod | DITTO, Diffusion Policy, ACT, VoxPoser, SayCan, Flat'n'Fold, BiFold, Imitator Game, Learning to Unfold Cloth |
| **Comparison axis** | features, licence, maturity, cost, fit to our action space | approach family, input, one-shot?, object type, evaluation, limitation |

**For 1.5, group by the five families** — it is the same spine as the project itself:
trajectory imitation · end-to-end policy learning · generative action modelling ·
hierarchical symbolic reasoning · model-based control. For each paper state the
classification, the contribution, and the limitation our work addresses. That structure *is*
the "classification, justifications and contributions" the rubric asks for.

---

## 6. 2.2 Development Methodology — name a lifecycle

The rubric asks for "data analytics with intelligent system development life cycle." A generic
description of our phases will not score full marks — **name a recognised lifecycle and map our
phases onto its stages.** CRISP-DM is the safe choice:

| CRISP-DM stage | Our phase |
|---|---|
| Business understanding | Phase 0 — problem framing, zero-update constraint |
| Data understanding | Phase 2 — ingest + EDA |
| Data preparation | Phase 1–2 — schema, cleaning, splits frozen |
| Modeling | Phases 3–4 and 6 — baseline, then four models |
| Evaluation | Phases 7–8 — L0–L3, perturbations, matched trials |
| Deployment | Phase 9 — hardware demo, released code |

Then describe the process: two-week Linear cycles, rotating integration owner, gates between
phases, the Friday "one plot or one number" rule.

---

## 7. 2.4 Resource plan — needs real costs

Specifications **and costs and justification** are all required. Structure:

| Category | Item | Spec | Cost | Justification |
|---|---|---|---|---|
| Hardware | SO-101 follower arm × 2 | LeRobot open-hardware | ⚠️ price it | bimanual folding needs two arms |
| Hardware | SO-101 leader arm × 1 | — | ⚠️ price it | teleoperation for primitive collection |
| Hardware | RGB-D cameras × 3 | e.g. RealSense D435 | ⚠️ price it | multi-view mitigates self-occlusion |
| Compute | University cluster GPU | 24 GB VRAM | $0 | primary training |
| Compute | Cloud GPU overflow | RunPod / Lambda | ⚠️ rate × hours | diffusion + MPC exceed the original 400 h estimate |
| Storage | Raw + processed datasets | VR-Folding ~80 GB, plus FoldDemo-60 | ⚠️ price it | — |
| Software | PyTorch, SoftGym, LeRobot, SAM, Qwen2.5-VL, diffusers | — | $0, open licences | list each licence explicitly |

⚠️ **Do not invent prices.** Pull live figures from the vendor pages and cite the date retrieved.
Fabricated costs are an easy correctness deduction.

**Also re-budget compute here.** The 400 GPU-hour figure predates Model 2 and Model 4. Diffusion
heads need more steps than ACT, and MPC scores K rollouts per control step at evaluation time
across ~600–1,500 episodes. State the revised number and how the gap is closed.

---

## 8. 2.5 Schedule — the rubric names two charts

**Gantt** must show tasks, timeline, **responsible team member**, and **status of deliverables**.
The timeline in `WORKFLOW.md` §11 has tasks and dates but is missing the owner and status
columns — add them.

**PERT** must show individual tasks and **dependencies**. `WORK_DIVISION.md` §3 is already a
dependency network; render it as a proper PERT with task nodes, and mark the critical path.

> Our critical path runs: data contract → success function → eval harness → episodes →
> Model 1. Everything else has slack. Say so on the chart — identifying the critical path is
> what makes a PERT chart an analysis rather than a diagram.

---

## 9. References — convert to IEEE

The Excellent descriptor names **IEEE** specifically. Three corrections are outstanding:

1. **DITTO author list is wrong** in team documents. Correct: Heppert, N., Argus, M.,
   Welschehold, T., Brox, T., & Valada, A. (2024), arXiv:2403.15203v2.
2. **Venue unverified** — the arXiv v2 states no conference. Do not write "IROS 2024" without
   confirming it.
3. **The Imitator Game year conflict** — team documents cite 2024; the arXiv id on file
   (2608.22301) indicates 2026. Resolve before submission.

---

## 10. Owner assignment

| Item | Pts | Owner |
|---|---|---|
| Pipeline Demo — extraction + cleaning | 3.0 | **Liza** |
| Pipeline Demo — EDA notebook | *(same)* | **Shreya** |
| Abstract Presentation deck | 2.0 | **all five**, Shreya assembles |
| 1.1 Background, 1.3 Deliverables | 1.5 | **Shreya** |
| 1.2 Requirements | 1.0 | **Vidushi** — she owns Model 1, so the AI requirements are hers |
| 1.4 Technology survey | 1.0 | **Zoheb** |
| 1.5 Literature survey | 1.0 | **Sujith** — he has the deepest baseline reading |
| 2.1 Data Management Plan | 1.0 | **Liza** |
| 2.2 Development Methodology | 1.0 | **Vidushi** |
| 2.3 WBS | 1.0 | **Shreya** — already drafted |
| 2.4 Resources + costs | 1.0 | **Zoheb** |
| 2.5 Gantt + PERT | 1.0 | **Sujith** |
| References → IEEE | 0.5 | **all** contribute, **Sujith** formats |

---

## 11. Order of work

1. **This week** — start extraction and cleaning (3-point item, longest lead time)
2. **This week** — 1.2 Requirements and 2.2 Methodology: both currently zero, both pure writing
3. **Next week** — EDA notebook; 1.4 and 1.5 survey tables
4. **Then** — 2.4 costs with live prices; Gantt and PERT with the rubric's required columns
5. **Last** — references to IEEE; assemble the deck and rehearse to 17 minutes

The two survey sections (1.4, 1.5) are the easiest full marks once the comparison tables exist,
because the content is already in the proposal and the reference folder — it just isn't in
table form yet.
