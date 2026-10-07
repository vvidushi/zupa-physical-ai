# WORKPLAN / PRD — Stream E (Zoheb Waghu)

**ZUPA · Team 4 · DATA 298A/298B · San José State University**
Owner: Zoheb Waghu · Branch: `zoheb` · Drafted 6 Oct 2026

> Personal execution plan for Stream E. Source of truth remains
> [`docs/WORK_DIVISION.md`](docs/WORK_DIVISION.md) and [`docs/WORKFLOW.md`](docs/WORKFLOW.md).
> This file tracks *my* deliverables, gates, and the tooling (`.claude/skills/`) I use to hit them.
> Nothing here overrides a team decision — the WORK_DIVISION mapping is still "confirm at standup."

---

## 1. What I own

| Term | Primary | Code home |
|---|---|---|
| **298A** | BiFold ingest + **DSL grammar** + skill library (cut 7→4) | `zupa/models/m3_hier/`, `zupa/skills/`, `scripts/ingest_bifold.py`, `data/processed/dsl/` |
| **298B** | **Model 3** — VLM → DSL → skills (Qwen2.5-VL + LoRA), embodiment grounding, closed loop | `zupa/models/m3_hier/policy.py` |

**My one-line thesis (WORKFLOW §4.3):** the DSL grammar is *the project's most defensible
original contribution*. Model 3's claim is **cross-embodiment semantic grounding** — intent
decomposition that generalizes to unseen procedures. Spend real time on the grammar.

---

## 2. Deliverables & acceptance criteria

These are lifted verbatim from the workflow gates so there is no ambiguity about "done".

| # | Deliverable | Acceptance (Done when) | WORKFLOW ref | Target |
|---|---|---|---|---|
| **E1** | **DSL grammar** — operators, argument types, addressable landmarks | Grammar frozen; every operator has a type signature; args resolve only to `LANDMARK_NAMES` + `fold_line_*` | §4.3.1, §2.5 | Week 8 |
| **E2** | **BiFold ingest + sentence→DSL parser** | `scripts/ingest_bifold.py` runs; **≥90%** of BiFold sentences parse to valid DSL *or* are explicitly rejected; emits `data/processed/dsl/*.jsonl` | §3.2 row 3, §4.3.2 | Week 8 |
| **E3** | **Skill library cut 7→4**: `grasp, fold, smooth, release` | 4 primitives defined in `zupa/skills/`; `pull/align/regrasp` documented as compositions or deferred to 298B | §2.5 | Week ~6 |
| **E4** | **Model 3 prototype** — VLM → ordered subgoals | VLM emits **valid DSL for ≥1 dev procedure**; parser + grammar in the loop | §4.3.3 | Week 9 |
| **E5** | **Embodiment grounding** — DSL args → robot-frame targets | DSL subgoal resolves to `Action` deltas via landmark `xyz`; respects `MAX_D_POS`/`MAX_D_ROT` | §4.3.4 | 298B |
| **H** | **298A handoff → myself (298B)** | DSL grammar frozen **+** BiFold parser at **≥90%** parse rate | WORK_DIVISION §5 | Week 8 |

**298B continuation (post-298A):** finish full VLM→DSL→skill loop, closed-loop execution,
L0–L3 comparison through the shared harness (Shreya's), failure labelling help in Phase 9.

---

## 3. Dependencies — what gates me, what I gate

**Blocks me (WORK_DIVISION §3.1):**
- Model 3 is blocked by: DSL grammar + BiFold parser (mine) **+ perception landmarks (A — Liza)**.
- Every model's numbers are blocked by the **eval harness (B — Shreya)**.
- The **data contract** (`schema.py`, `constants.LANDMARK_NAMES`) must be ratified by all five.

**Good news — I am mostly unblocked today (WORK_DIVISION §3.2):**
- `constants.LANDMARK_NAMES` is already defined and FROZEN → **DSL grammar design can start now.**
- BiFold dataset already obtained → **parser work can start now.**
- Longest runway of the five (WORK_DIVISION §4): moderate throughout 298A, heavy 298B wks 1–6.

**I gate:** nothing else blocks on my 298A output until Model 3 itself (298B). The one hard
handoff is grammar-freeze + parser to my own 298B self.

---

## 4. Execution plan (298A, by week)

Dates anchored to WORKFLOW (298A: Oct 4 → ~Dec 12).

### Now → Week 2 — Design on paper (unblocked)
- [ ] **E1a** Draft DSL grammar v0: enumerate operators. Start from the 4 skills
  (`grasp/fold/smooth/release`) as the verb set; args typed over `LANDMARK_NAMES`,
  `fold_line_*`, and `Level` (L0–L3).
- [ ] **E1b** Write the grammar as an EBNF + a `pydantic`/`dataclass` AST in `zupa/models/m3_hier/dsl.py`.
- [x] **E3** 4 skill primitives in `zupa/skills/` (`grasp/fold/smooth/release`); `pull/align/regrasp` documented as `COMPOSITIONS`. DSL→skill binding in `m3_hier/grounding.py`.
- [ ] Confirm the DSL landmark vocab matches `constants.LANDMARK_NAMES` exactly (no drift).

### Weeks 2–4 — BiFold ingest + parser
- [ ] **E2a** `scripts/ingest_bifold.py`: download → pair each language annotation with its video
  segment → write `data/manifests/bifold.json` (sha256 + license + date).
- [ ] **E2b** Sentence→DSL parser: BiFold ships **templated sentences, not DSL** — this layer is mine.
- [ ] **E2c** Emit `data/processed/dsl/*.jsonl` as `(video_segment, subgoal_sequence)` pairs.
- [ ] **E2d** Measure parse rate; iterate grammar until **≥90%** parse-or-explicit-reject.
- [ ] Wire `load_dsl_pairs(split)` in `zupa/interfaces/loaders.py` (respects held-out guard).

### Weeks 5–8 — Freeze + VLM prototype
- [ ] **E1c** **Freeze the grammar** (Week 8 handoff). Tag it; no edits in 298B without a version bump.
- [~] **E4** Qwen2.5-VL + LoRA scaffold built: canonical DSL text serde (`dsl.to_text`/`parse_program`), SFT dataset builder (`vlm_dataset.py`), training skeleton (`scripts/train_m3_lora.py`, `--dry-run` works), `VLMSubgoalEmitter` consumes a trained adapter. **Remaining:** attach demo frames (vision channel), run on GPU, show valid DSL for ≥1 dev procedure.
- [ ] **E5 (start)** Embodiment grounding stub: DSL arg → landmark `xyz` → `Action` delta.
- [ ] Fill `HierarchicalDSLPolicy.reset()` / `.act()` in `m3_hier/policy.py` (currently `NotImplementedError`).

### Weeks 9–10 — Close-out
- [ ] Contribute Model 3 status to the 298A report; one plot/number every Friday (WORK_DIVISION §7).
- [ ] Record parse-rate table + a sample DSL program as a report artifact (addresses PR1 "no evidence" gap, §8).

---

## 5. Risks (mine)

| Risk | Impact | Mitigation |
|---|---|---|
| Grammar churns after freeze | Invalidates parser + VLM supervision | Freeze by Week 8; version + tag; changes need a bump |
| BiFold sentences won't hit 90% parse | Blocks Model 3 supervision | Build an explicit-reject path early; count rejects as handled |
| Perception landmarks slip (dep on A) | Grounding (E5) stalls | E1–E4 need only the *vocabulary*, not live landmarks — stay on the paper/parse track |
| Scope creep into 298B | 298A has no headline for Model 3 | 298A bar is deliberately low: grammar frozen + ≥1 dev procedure. Don't gold-plate. |

---

## 6. Tooling — `.claude/skills/` (local, uncommitted)

15 repos cloned under `.claude/skills/` to accelerate this plan. **Not committed** to `zoheb`
(kept local; see §7). Relevance to Stream E:

| Repo | Use for |
|---|---|
| `ECC` (everything-claude-code) | Claude Code workflow patterns for the whole stream |
| `prompt-master` | Prompting Qwen2.5-VL for subgoal/DSL emission (E4) |
| `cosmos` (NVIDIA) | World-foundation-model reference — VLM/video understanding, cross-check for E4 |
| `genesis-world` | Embodied-AI physics sim reference — cross-reference for envs + grounding (E5) |
| `Agent-Reach`, `gbrain`, `gstack`, `caveman`, `taste-skill`, `stop-slop`, `claudex-loop`, `archify` | Claude/agent dev-productivity skills |
| `build-your-own-x`, `awesome`, `freeCodeCamp` | General reference/learning |

> Honest note: several of these are general dev-productivity skills, not ZUPA-domain. The
> directly load-bearing ones for Stream E are `prompt-master`, `cosmos`, `genesis-world`, and `ECC`.

---

## 7. Git discipline

- **Work only on branch `zoheb`** (rebased onto `origin/main` @ `6aee391`).
- `.claude/skills/` clones are **local, uncommitted** (decision: keep local for now).
- When committing Stream-E code, keep `main` clean; integrate via PR on the team's Wed cadence (§7).
- `data/` is never committed — only `data/manifests/` (README ground rule 4).
- `configs/splits.yaml` is FROZEN — the 3 held-out procedures are untouched until 298B Phase 7.
