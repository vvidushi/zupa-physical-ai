# document

Team documents for ZUPA (DATA 298A/298B, Team 4).

## Deliverables

| File | What |
|---|---|
| `ZUPA_Abstract_Final.docx` | Template 1 abstract, 399 words |
| `Data Science Project Proposal (1).pptx` | Proposal presentation deck |
| `T4.A3.pdf` | Progress Report 1, submitted 24 Sep 2026 (scored 3/5) |

## Workbook 1 sections

| File | Section | Owner |
|---|---|---|
| `ZUPA_1.1_Background.md` / `.docx` | 1.1 Background & Executive Summary — need/problem/goals, approach, contributions | Vidushi (draft: Zoheb) |
| `ZUPA_1.2_Requirements.md` / `.docx` | 1.2 Project Requirements — 31 requirements with thresholds, verification methods and traceability | Vidushi |
| `ZUPA_1.3_Deliverables.md` / `.docx` | 1.3 Project Deliverables — reports, prototypes, dev applications, data (D1–D19) | Vidushi (draft: Zoheb) |
| `ZUPA_1.4_Technology_Survey.md` / `.docx` | 1.4 Technology & Solution Survey — tools/frameworks compared on licence, maturity, cost, fit | Zoheb |
| `ZUPA_1.5_Literature_Survey.md` / `.docx` | 1.5 Literature Survey — five policy families + protocol, classification/contribution/limitation + comparison | Sujith (draft: Zoheb) |
| `ZUPA_2.1_Data_Management.md` / `.docx` | 2.1 Data Management Plan — collection, management, storage, usage; held-out guard | Liza (draft: Zoheb) |
| `ZUPA_2.2_Methodology.md` / `.docx` | 2.2 Development Methodology — CRISP-DM mapped onto our phases | Vidushi |
| `ZUPA_2.3_Organization_WBS.md` / `.docx` | 2.3 Organization Plan — work breakdown structure (phases → deliverables → work packages) | Zoheb |
| `ZUPA_2.4_Resource_Plan.md` / `.docx` | 2.4 Resource Plan & Costs — live-priced cost table + GPU-hour re-budget | Zoheb |
| `ZUPA_2.5_Schedule.md` / `.docx` | 2.5 Schedule — Gantt (tasks/owner/status) + PERT (dependencies, critical path) | Zoheb |
| `ZUPA_References_IEEE.md` / `.docx` | References in IEEE format; 3 citation errors verified/fixed | Zoheb |
| `ZUPA_Literature_2025-2026.md` / `.docx` | Recent (2025–2026) literature supplement — 21 papers grouped by ZUPA family with integration notes | Zoheb |
| `ZUPA_Abstract_Presentation.pptx` | Designed 10-slide abstract deck (native PowerPoint, clean-academic, 16:9) | Zoheb |
| `abstract_deck_web/index.html` | Abstract deck as a Swiss-style single-HTML web presentation (presenter mode, 10 slides) | Zoheb |
| `ZUPA_Abstract_Presentation_frontend.html` | Abstract deck as an animated single-HTML deck (frontend-slides, blueprint style, 10 slides) | Zoheb |
| `ZUPA_Abstract_Presentation_Deck.md` / `.pptx` | Earlier plain 8-slide deck (pandoc) — superseded by the designed decks above | Zoheb |
| `ZUPA_Workbook1_Plan.md` | Rubric breakdown: where the 15 points are, what each criterion needs | — |
| `ZUPA_Workbook1_Sprint.md` | 4-day sprint to the 7 Oct deadline, day by day | — |
| `ZUPA_Workbook1_Progress.md` / `.docx` | Stream E (Model 3) progress and remaining jobs — E1–E5 status, code/tests, engineering | Zoheb |

The `.md` file is the source of truth; the `.docx` is generated from it. Edit the markdown
and regenerate rather than hand-patching Word, or the two drift apart.

**Compiled workbook:** `ZUPA_Workbook1.docx` is all 11 sections (1.1–2.5 + References) in
rubric order with a title page and table of contents. Rebuild it after editing any section:
`bash compile_workbook1.sh` (concatenates the section `.md` files and runs pandoc).

## Planning

| File | What |
|---|---|
| `ZUPA_Workflow.md` | Phased execution plan — nine phases, two gates, data pipeline, timeline, risks |
| `ZUPA_Work_Division.md` | Five work streams, dependency map, handoff contracts, critical path |
| `ZUPA_Horizontal_Workflow.svg` | Workflow diagram (also rendered in the repository README) |
| `ZUPA_Linear_Import.csv` | 67 issues imported to Linear on 4 Oct 2026 — kept as the record of what was created |

## Note on duplicates

Several of these files also exist under `docs/` from an earlier commit
(`docs/WORKFLOW.md`, `docs/WORK_DIVISION.md`, `docs/abstract/`, `docs/proposal/`,
`docs/reports/`, `docs/workbook1/`). This folder is the one the team works from.
