# Workbook 1 — 4-day sprint

**Due Wednesday 7 October 2026.** Today is Sunday 4 October.
15 points · 5 people · 4 days including today.

---

## 0. Read this first

**Only one item has a dependency chain. Everything else is parallel writing.**

```
Liza: locate data → extract → clean  ──►  Shreya: EDA notebook  ──►  Pipeline Demo with ISA
                                                                      (3 points)
```

That chain is the critical path. If it slips a day, 3 of 15 points are at risk and nothing can
recover them. **The other 12 points are five people writing in parallel with zero
interdependence** — nobody is blocked by anybody.

### Two things to do in the next hour

1. **Book the ISA slot.** The Pipeline Demo is assessed *with the ISA*. Their calendar is the
   one thing you do not control. Book it before writing a single word.
2. **Find the VR-Folding data.** The 09/18 minutes record an ~80 GB download, but it is not on
   Shreya's machine. Confirm who has it and where. If nobody does, the pipeline work starts with
   a re-download and that changes the whole plan — you need to know today, not Tuesday.

---

## 1. Who owns what

Two items each, split so nobody waits on anybody.

| Person | Sections | Pts |
|---|---|---|
| **Liza** | Pipeline: extraction + cleaning · 2.1 Data Management Plan | 3.0 shared + 1.0 |
| **Shreya** | Pipeline: EDA notebook · 1.1 Background · 1.3 Deliverables · 2.3 WBS | 3.0 shared + 2.5 |
| **Vidushi** | 1.2 Requirements · 2.2 Development Methodology | 2.0 |
| **Sujith** | 1.5 Literature Survey · 2.5 Gantt + PERT · References → IEEE | 2.5 |
| **Zoheb** | 1.4 Technology Survey · 2.4 Resources + costs | 2.0 |

Shreya's load is heaviest, but 1.1, 1.3 and 2.3 are largely **reformatting work that already
exists** — the proposal, the abstract, and `ZUPA_Work_Division.md`. The genuinely new work is
the EDA notebook.

---

## 2. Day by day

### Sunday 4 Oct — unblock and start

| Who | Do today |
|---|---|
| **All** | 30-minute call: ratify this split, confirm who holds VR-Folding, agree the thresholds in 1.2 |
| **Shreya** | **Book the ISA demo slot.** Then start 1.1 / 1.3 / 2.3 from existing documents |
| **Liza** | Locate the data. Begin extraction — decode to fixed resolution and frame rate, write a manifest |
| **Vidushi** | Start 1.2 Requirements. The spec is in `ZUPA_Workbook1_Plan.md` §4 |
| **Sujith** | Start 1.5. Group the papers by the five families — that grouping *is* the rubric's "classification" |
| **Zoheb** | Start 1.4. Look up live prices for 2.4 while you are at it |

### Monday 5 Oct — everything drafted

| Who | Done by end of day |
|---|---|
| **Liza** | **Cleaning complete.** Masks generated, corrupt episodes dropped and logged, data in `Obs` schema. **This unblocks Shreya.** |
| **Shreya** | 1.1, 1.3, 2.3 drafted. EDA notebook skeleton ready to run the moment Liza's data lands |
| **Vidushi** | 1.2 and 2.2 drafted |
| **Sujith** | 1.5 drafted; Gantt and PERT built |
| **Zoheb** | 1.4 drafted; 2.4 cost table filled with real figures and retrieval dates |

### Tuesday 6 Oct — EDA, review, assemble

| Who | Done by end of day |
|---|---|
| **Shreya** | **EDA notebook complete and runs top to bottom.** Six plots minimum (see §3) |
| **Liza** | 2.1 Data Management Plan — write it from what you actually did, not speculatively |
| **Sujith** | References converted to IEEE; the three known citation errors fixed |
| **All** | **Cross-review swap** (see §4), then assemble into one document |

### Wednesday 7 Oct — fix and submit

- Morning: apply review fixes, final read of the assembled workbook
- **Pipeline Demo with the ISA**
- Submit

---

## 3. The EDA notebook — what it must contain

Six plots, each tied to a decision the team made. An EDA that only describes the data scores
lower than one that justifies a choice.

| Plot | The decision it supports |
|---|---|
| Episode length histogram | sets the action-chunk horizon `H` |
| Procedure / garment counts | shows the 7 dev / 3 held-out split is balanced |
| **Landmark visibility rate per landmark** | self-occlusion is our headline perception failure |
| Mask area over time by fold stage | evidence that cloth state changes after every contact |
| Action magnitude distribution | validates the `MAX_D_POS` / `MAX_D_ROT` clipping limits |
| Missing / corrupt frame rate | the data-quality claim |

Deliverable: `notebooks/01_eda.ipynb`, committed, runs top to bottom without errors.

---

## 4. Cross-review — Tuesday evening, 30 minutes

Every section gets a second reader. This is the cheapest available defence against the errors
that cost marks on Progress Report 1 — a wrong author list, missing percent signs, a claim with
no evidence behind it.

| Section | Author | Reviewer |
|---|---|---|
| 1.1, 1.3, 2.3 | Shreya | Vidushi |
| 1.2, 2.2 | Vidushi | Shreya |
| 1.4, 2.4 | Zoheb | Sujith |
| 1.5, References | Sujith | Zoheb |
| 2.1, Pipeline | Liza | Shreya |

**Reviewer checks three things only:** does every claim have evidence attached · is every number
sourced · do 1.4 and 1.5 avoid repeating each other.

---

## 5. Four traps that cost marks

1. **1.4 and 1.5 are different sections.** 1.4 = tools and products you could *use* (LeRobot,
   SoftGym, SAM, Qwen2.5-VL, RunPod). 1.5 = research papers and their *claims* (DITTO, Diffusion
   Policy, ACT, VoxPoser). Writing the same content twice loses a mark in both.
2. **2.2 wants a *named* lifecycle**, not a description of your process. Map your phases onto
   CRISP-DM explicitly — the table is in `ZUPA_Workbook1_Plan.md` §6.
3. **2.5 needs two charts.** Gantt *with responsible member and deliverable status columns*, and
   a PERT *with the critical path marked*. Our critical path: data contract → success function →
   eval harness → episodes → Model 1.
4. **References must be IEEE.** Three known errors: the DITTO author list is wrong in current
   team documents (correct is Heppert, Argus, Welschehold, Brox & Valada), the venue "IROS 2024"
   is unverified, and The Imitator Game year is inconsistent (documents say 2024, the arXiv id on
   file indicates 2026).

---

## 6. If you fall behind

Triage in this order. Protect the top, sacrifice the bottom.

| Priority | Item | Why |
|---|---|---|
| 1 | **Pipeline Demo** | 3 points, unrecoverable, and it needs the ISA's calendar |
| 2 | 1.2, 2.2 | Currently zero. Pure writing, fully in your control |
| 3 | 2.5 Gantt + PERT | Both inputs already exist; this is formatting |
| 4 | 1.4, 1.5 | Content exists in the proposal and reference folder — it just isn't in table form |
| 5 | 2.4 costs | Needs external lookups, the slowest per point |
| 6 | References → IEEE | Last, but **do not skip the three error fixes** — a wrong citation is a correctness deduction, not a formatting one |

**A thin but honest section scores above a padded one.** If 2.4 has three costed items with
sources instead of eight invented ones, write the three.

---

## 7. Unknown — resolve today

**Is the Abstract Presentation (2 points) also on 7 October, or scheduled separately?** It is a
live presentation with the professor, 8 slides, 17 minutes plus 3 for questions, all five members
present. If it falls on the 7th, this sprint is 15 points in 4 days and the deck has to be built
and rehearsed in parallel with everything above. Confirm the date before you plan Monday.

---

*Rubric breakdown and section specs: `ZUPA_Workbook1_Plan.md`
Project-wide stream ownership: `ZUPA_Work_Division.md`*
