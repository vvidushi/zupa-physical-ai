# ZUPA — Work Division & Dependency Map

**Team 4 · DATA 298A/298B · San José State University**
Liza Bharatkumar Lad · Shreya Akotiya · Sujith Dugyala · Vidushi Verma · Zoheb Waghu

Drafted 4 October 2026 · 298A ends ~12 December 2026

---

## 1. How this split was built

Five people, but **nine workstreams**: data, perception, simulation, evaluation harness,
baseline, and four models. So each person owns roughly two — paired so that the pair is either
**sequential in time** (one is 298A-heavy, the other 298B-heavy) or **technically coupled**
(the same person owns both sides of an interface, so it cannot drift).

Assignments carry forward what the 09/13 and 09/18 minutes already recorded, rather than
reshuffling people who have context:

| From the minutes | Carried into |
|---|---|
| Sujith + Vidushi → DITTO baseline replication | Sujith owns the baseline outright |
| Zoheb + Liza → external dataset acquisition | Liza owns data/perception; Zoheb owns BiFold → Model 3 |
| Shreya + Vidushi → SoftGym configuration | Shreya owns simulation + the evaluation harness |
| Vidushi owns the GitHub repo | Vidushi owns Model 1 and the shared demo encoder |

> **Confirm this mapping at the next standup before anyone starts.** It is a proposal built from
> the meeting record, not a decision.

---

## 2. The five streams

| | Owner | 298A primary | 298B primary |
|---|---|---|---|
| **A** | **Liza Bharatkumar Lad** | Data & perception | Perception hardening · failure labelling |
| **B** | **Shreya Akotiya** | Simulation env + evaluation harness | Runs all experiments · statistics |
| **C** | **Sujith Dugyala** | DITTO baseline reproduction | Model 4 — cloth world model + MPC |
| **D** | **Vidushi Verma** | Model 1 (ACT) + shared demo encoder | Model 2 — diffusion policy |
| **E** | **Zoheb Waghu** | BiFold ingest + DSL grammar | Model 3 — VLM → DSL → skills |

**Why these pairings**

- **C** — DITTO finishes mid-November; Model 4 doesn't start until 298B. No overlap, and both are
  "estimate state, then act on the estimate" problems.
- **D** — Model 2 reuses Model 1's encoder *verbatim*. One owner on both sides means the
  conditioning interface cannot drift, which is the single thing that would invalidate the
  Model 1 vs Model 2 comparison.
- **E** — Zoheb already acquired BiFold; BiFold is the training source for the DSL translator.
  Ingest and consumer are the same person.
- **B** — Shreya configured SoftGym; the evaluation harness runs inside it. Also the only stream
  with no model of its own, which is correct: **the person who runs the experiments should not
  own a model competing in them.**

---

## 3. Dependency map

```mermaid
flowchart TD
    CONTRACT["SHARED · data contract<br/>schema.py + landmark vocabulary<br/>ALL FIVE must agree"]

    SUCCESS["B · success function<br/>TAU, EPS, fold templates"]
    SIM["B · SoftGym env<br/>exposing Obs/Action"]
    HARNESS["B · eval harness<br/>matched trials"]

    PERC["A · perception stack<br/>masks, landmarks, stage"]
    DEMOS["A · FoldDemo-60<br/>60 consented videos"]

    EPISODES["B+D · ~2500 SoftGym episodes"]
    ENCODER["D · demo encoder"]

    DITTO["C · DITTO reproduction"]
    M1["D · Model 1 ACT"]
    M2["D · Model 2 diffusion"]
    M4["C · Model 4 world model"]

    BIFOLD["E · BiFold ingest"]
    DSL["E · DSL grammar"]
    M3["E · Model 3 VLM"]

    CONTRACT --> SIM & PERC & ENCODER & DSL
    CONTRACT --> SUCCESS
    SUCCESS --> HARNESS
    SIM --> HARNESS
    SIM --> EPISODES
    PERC --> DEMOS
    PERC --> DITTO
    PERC --> EPISODES
    DEMOS --> DITTO
    EPISODES --> M1 & M4
    ENCODER --> M1 --> M2
    BIFOLD --> DSL --> M3
    PERC --> M3
    HARNESS --> DITTO & M1 & M2 & M3 & M4

    style CONTRACT fill:#ffe7e7,stroke:#aa4444,color:#000
    style SUCCESS fill:#fff3cd,stroke:#d39e00,color:#000
    style HARNESS fill:#e7e7ff,stroke:#4444aa,color:#000
```

### 3.1 The hard dependencies

| This | is blocked by | owner of the blocker |
|---|---|---|
| **Everything** | the data contract (`schema.py`, landmark vocabulary) | all five, must ratify together |
| Evaluation harness | success function thresholds | B |
| Evaluation harness | SoftGym env exposing `Obs`/`Action` | B |
| ~2,500 training episodes | SoftGym env **and** perception stack | B, A |
| Model 1 | episodes + demo encoder | B, D |
| Model 2 | **Model 1's encoder, frozen and unchanged** | D |
| Model 4 | episodes + forward-model training data | B |
| Model 3 | DSL grammar + BiFold parser + perception landmarks | E, A |
| DITTO on garments | perception masks + FoldDemo-60 | A |
| **Every model's numbers** | the evaluation harness | B |
| FoldDemo-60 recording | IRB/consent clearance | unassigned — see §6 |

### 3.2 Independent — start today, nothing blocks these

| Work | Owner | Why it's unblocked |
|---|---|---|
| DITTO stood up on **rigid objects**, reproduce Table II | C | Uses DITTO's own data. Needs nothing from the team. Already underway — repo cloned, CUDA 12.1 issues being fixed. |
| **DSL grammar design** — operators, argument types, addressable landmarks | E | Pure design work on paper. Needs only the landmark vocabulary, which is one afternoon. |
| BiFold download + sentence→DSL parser | E | Dataset already obtained. |
| SoftGym env bring-up | B | PyFlex Docker container already built per 09/22 minutes. |
| Flat'n'Fold ingest | A | *Soft-blocked* — access request pending. Chase it. |
| Demo encoder (frozen video backbone) | D | Independent of episodes; can be built and unit-tested on any video. |

**Read:** four of five people can work productively this week without waiting on anyone.

---

## 4. Load balance

| Owner | 298A weeks | 298B weeks | Peak period | Notes |
|---|---|---|---|---|
| **A** Liza | heavy wks 2–6 | moderate | Oct–Nov | FoldDemo-60 is 60 videos; front-loaded |
| **B** Shreya | heavy wks 1–3, then steady | **heaviest** | Jan–Apr | Runs 600–1,500 episodes in 298B |
| **C** Sujith | heavy wks 3–6 | heavy wks 1–10 | Nov, then Feb–Mar | Clean handoff between the two |
| **D** Vidushi | **heaviest** wks 5–9 | heavy wks 1–6 | Nov–Dec | Model 1 is the only model that must *finish* in 298A |
| **E** Zoheb | moderate throughout | heavy wks 1–6 | even | Longest runway; DSL design can start now |

**Two imbalances to watch**

1. **Vidushi carries the 298A critical path.** Model 1 must be complete by December while nobody
   else has a finishing deadline. If it slips, 298A has no headline result. → Sujith joins Model 1
   from week 7 once DITTO is through Gate 3.
2. **Shreya's 298B load is the largest in the project.** Running every experiment for five
   conditions across four levels plus perturbations is the single biggest time sink.
   → Automate the runner in Phase 1, and A + E help with failure labelling in 298B Phase 9.

---

## 5. Handoff contracts

What each person must hand over, and by when, for the next person to start.

| From | To | Artifact | By |
|---|---|---|---|
| All five | All five | `schema.py` merged — `Obs`, `Action`, `Demo`, landmark vocabulary | **Week 2** |
| B | everyone | `success()` with validated `TAU`/`EPS` (≥90% agreement on 30 hand-labelled episodes) | Week 3 |
| B | everyone | Eval harness passing Gate 1 with a random agent | Week 3 |
| A | C, D, E | Perception checkpoint — masks + landmarks, with IoU and PCK reported | Week 5 |
| B + D | D, C | ~2,500 episodes in `data/processed/episodes/` | Week 6 |
| D | D (298B) | Demo encoder, **frozen** — Model 2 must reuse it unmodified | Week 7 |
| A | C | FoldDemo-60, 7/3 split applied | Week 6 |
| E | E (298B) | DSL grammar frozen + BiFold parser at ≥90% parse rate | Week 8 |
| C | all | DITTO Table II reproduced + per-stage cloth failure attribution | Week 6 |

---

## 6. Unassigned work — assign these at the next standup

These have no owner and three of them block other people.

| Work | Blocks | Suggested |
|---|---|---|
| **IRB / consent clearance** for recording participants | FoldDemo-60 entirely | A — it gates her own stream |
| **Success function thresholds** — `TAU`, `EPS`, fold templates | all data collection | B |
| **Hardware go/no-go** — 2 SO-101 followers, 1 leader, 3 cameras | whether hardware exists in the plan at all | whoever has the faculty contact |
| **Linear board** + instructor/ISA as admins | nothing technical, but it is a graded field | rotating integrator |
| **GPU budget instrumentation** | the 400-hour estimate predates diffusion + MPC | B |
| Weekly integration owner (rotating) | merge conflicts | rotate alphabetically |

---

## 7. Weekly rhythm

| When | What |
|---|---|
| Mon 30 min | Standup — blockers only, not status |
| Wed | Integration owner merges to `main`, runs the smoke test |
| Fri | **Each owner posts one plot or one number.** Not prose. |
| Biweekly | Cycle close — what moved, what is at risk |

The Friday rule exists because of §8.

---

## 8. Note on Progress Report 1 (3/5)

I don't have the rubric or the grader's comments, so this is inference from the submitted
document — treat it as a hypothesis, and ask the professor directly.

**What stands out in Part A.** Section 3 is the actual substance of 298A, and it is near zero:

| Row | Planning | Investigation | Complete | Document |
|---|---|---|---|---|
| 3.3 Data Pre-processing | 15% | 10% | 5% | 0% |
| 3.4 Data Preparation | 10% | 10% | 0% | 0% |
| 3.5 Data Transformation | 10% | 10% | 0% | 0% |
| 3.6 Data Statistics | 5% | 5% | 0% | 0% |

Meanwhile section 1 and 2 rows sit at 65–100%. A reader sees a team that has planned
thoroughly and **built almost nothing**, which is a fair description of where the project was on
24 September.

**Four likely deductions, all fixable:**

1. **No evidence attached.** The minutes describe activity — "drafted a preprocessing script",
   "recorded test demonstrations" — with no output shown. No mask image, no frame count, no table.
   Claims without artifacts read as intentions.
2. **No data statistics at all.** Row 3.6 is 5/5/0/0. By the next report you should have: episode
   counts, video durations, garment type distribution, landmark visibility rates, mask IoU.
   This is the cheapest row on the form to raise and it is currently the lowest.
3. **Formatting error in the References row** — `80% 85 80 75`, three values missing the percent sign.
4. **Unverified citation.** DITTO is cited as *IROS 2024*. The PDF in this folder (arXiv:2403.15203v2,
   2 Oct 2024) states no venue, and the author list used elsewhere in the team's documents is wrong —
   it is **Heppert, Argus, Welschehold, Brox & Valada**.

**What to do for Progress Report 2**

- Attach real outputs: a mask overlay, a landmark detection figure, the DITTO Table II
  reproduction next to the published values, a dataset statistics table.
- Report **numbers, not percentages**, wherever a number exists. "2,487 episodes generated,
  mean length 34 steps" beats "Data Collection: 60%".
- Move section 3 rows by doing section 3 work — which is exactly what streams A and B are for.
- Fix the citation.

This is why §7 says each owner posts **one plot or one number** every Friday. Progress Report 2
should be assembled from twelve weeks of those, not written the night before.
