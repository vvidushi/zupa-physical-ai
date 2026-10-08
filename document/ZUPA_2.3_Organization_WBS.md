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
