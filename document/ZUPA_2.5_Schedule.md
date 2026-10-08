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
