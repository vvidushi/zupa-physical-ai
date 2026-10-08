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
