# Workbook 1 — Progress Report: Stream E (Model 3)

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · Stream E — BiFold ingest + DSL grammar → Model 3 (VLM → DSL → skills)
Draft 7 October 2026

---

## E.0 Summary

Stream E owns the hierarchical model: a vision-language model reads one demonstration, emits a
**domain-specific language (DSL)** of folding subgoals, and a small **skill library** executes
them with frozen weights. The semester's plan splits this into five deliverables (E1–E5). As of
this report the full **VLM → DSL → skills** loop runs end to end on fixtures, with **54 unit
tests passing**; the two items that remain are the ones that require external inputs — the real
BiFold dataset and a GPU training run — not further design.

| ID | Deliverable | Acceptance gate | Status |
|---|---|---|---|
| **E1** | DSL grammar — operators, typed arguments, addressable landmarks | Grammar frozen; args resolve only to `LANDMARK_NAMES` + `fold_line_*` | **Live (v0), not yet frozen** |
| **E2** | BiFold ingest + sentence→DSL parser | `ingest_bifold.py` runs; ≥90% of BiFold sentences parse or are explicitly rejected | **Pipeline complete; real-data run pending** |
| **E3** | Skill library — `grasp, fold, smooth, release` | 4 primitives; `pull/align/regrasp` as compositions | **Done** |
| **E4** | Model 3 prototype — VLM → ordered subgoals | VLM emits valid DSL for ≥1 dev procedure | **Scaffolded; needs frames + GPU** |
| **E5** | Embodiment grounding — DSL args → robot-frame targets | Subgoal → `Action` deltas via landmark `xyz`, within limits | **Done (prototype, position-only)** |
| **H** | 298A handoff to self (298B) | Grammar frozen **and** parser ≥90% on real BiFold | **In progress** |

---

## E.1 What is complete

### Skill library (E3)

The four manipulation primitives — `grasp`, `fold`, `smooth`, `release` — are implemented as
frozen, reusable, DSL-agnostic controllers in `zupa/skills/primitives.py`. Each exposes a
`target(obs)` (the world-frame point to drive toward, or `None` when occluded) and a
`terminal_gripper` command. The three dropped verbs from the original seven — `pull`, `align`,
`regrasp` — are documented as **compositions** of the four (`COMPOSITIONS`), not new grammar, in
line with the §2.5 decision to cut seven primitives to four. Model 3 binds DSL operations to
skills through `skill_for(op)` in `grounding.py`, keeping the library reusable by other streams.

### Embodiment grounding (E5, prototype)

`grounding.py` resolves a DSL argument to a metric target using the live landmarks and clips the
resulting displacement to `MAX_D_POS`. The controller carries its own end-effector position by
dead reckoning, since the shared `Obs` has no proprioception by design. The prototype is
**position-only** (`d_rot` left zero), fold lines proxy to the centerline, and occluded landmarks
are reported rather than guessed — orientation control, fold-line geometry, and occlusion
recovery are scheduled for 298B. The zero-update policy `HierarchicalDSLPolicy` ties this
together: `reset(demo)` produces a validated plan by forward inference only (no gradient step),
and `act(obs)` executes one grounded subgoal at a time.

---

## E.2 What is live but not yet frozen

### DSL grammar (E1)

The grammar is implemented and validated in code (`zupa/models/m3_hier/dsl.py`): four operators
with typed arguments, a dataclass AST, and a `validate()` that rejects any out-of-vocabulary
reference. The landmark and fold-line vocabularies are frozen against the shared data contract
(`constants.LANDMARK_NAMES`). A canonical text form (`to_text` / `parse_program`) gives the VLM a
deterministic target language with a validating inverse. The surface syntax (EBNF v0) is
**deliberately not frozen** — the Week 8 freeze will ratify it, after which changes require a
version bump. This is the single most defensible original contribution of Stream E, so the
freeze is held until the BiFold parse evidence is in.

### BiFold sentence → DSL parser (E2)

`parser.py` converts BiFold's templated language into DSL. It is **total**: every sentence
yields either a valid program or an *explicit rejection with a reason* — there is no silent drop,
which is exactly what the ≥90% "parse-or-reject" gate measures. The lexicon maps 22 landmark
phrases and 24 verb synonyms, and resolves pronoun and implicit-source coreference
("grasp the corner, then fold **it**…"). On the eight-sentence sample corpus the parse rate is
100%; the gate on *real* BiFold text cannot be claimed until the dataset is ingested.

---

## E.3 What is scaffolded (needs external inputs)

### BiFold real ingest (E2)

The ingest path is built so that dropping in the dataset is the only remaining step.
`bifold.py` is a **format-adaptive adapter** — it auto-detects common text/segment fields,
accepts dotted-path overrides, joins list-of-step instructions, and absorbs JSONL, wrapped-JSON,
and directory layouts (BiFold's exact released fields are unverified, so the adapter adapts rather
than hard-coding one schema). `ingest_bifold.py` reports the parse rate, records source + SHA-256
+ statistics in a manifest, and exits non-zero if the gate fails. `download_bifold.py` prepares
and checksums `data/raw/bifold/` and points at the official source (arXiv:2501.16458,
`github.com/Barbany/bifold`). **Remaining:** obtain the real annotations and confirm ≥90%,
widening the lexicon where it rejects.

### Model 3 VLM prototype (E4)

The training path is in place end to end. `vlm_dataset.py` builds supervised fine-tuning examples
from the DSL pairs, round-tripping every target through `parse_program` so only clean supervision
enters the set. `train_m3_lora.py` has a `--dry-run` that builds and validates the dataset with no
heavy dependencies, and a real path that attaches a LoRA adapter (r=16, α=32) to Qwen2.5-VL.
`VLMSubgoalEmitter` loads the base model plus adapter and decodes through `parse_program`; a
`ScriptedSubgoalEmitter` runs the loop today for testing. Because the LoRA is fit **offline** and
inference is forward-only, Model 3 stays zero-update. **Remaining:** wire the demo frames (the
vision channel), run on a GPU, and demonstrate valid DSL for ≥1 dev procedure.

---

## E.4 Code and tests

| Module | Role |
|---|---|
| `zupa/models/m3_hier/dsl.py` | DSL types, validation, canonical text serde |
| `zupa/models/m3_hier/parser.py` | Total BiFold sentence → DSL parser |
| `zupa/models/m3_hier/bifold.py` | Format-adaptive BiFold annotation adapter |
| `zupa/models/m3_hier/emitter.py` | `SubgoalEmitter`: scripted + Qwen2.5-VL/LoRA |
| `zupa/models/m3_hier/grounding.py` | DSL op → skill binding (`skill_for`) |
| `zupa/models/m3_hier/policy.py` | `HierarchicalDSLPolicy` — zero-update reset/act |
| `zupa/models/m3_hier/vlm_dataset.py` | SFT dataset builder from DSL pairs |
| `zupa/skills/primitives.py` | Four skill primitives + geometry + compositions |
| `scripts/ingest_bifold.py` | BiFold → `data/processed/dsl/*.jsonl` + manifest |
| `scripts/download_bifold.py` | Prepare + checksum the raw BiFold drop |
| `scripts/train_m3_lora.py` | Qwen2.5-VL + LoRA training (dry-run + GPU path) |

**Tests — 54 passing**, across `test_dsl.py`, `test_parser.py`, `test_dsl_text.py`,
`test_bifold.py`, `test_vlm_dataset.py`, `test_policy.py`, `test_skills.py`. Coverage spans
vocabulary validation, parser totality and coreference, skill grounding geometry, the policy
control loop, adapter robustness, and SFT supervision cleanliness.

---

## E.5 Engineering status

- Work landed on branch `zoheb`; the Stream E commits were merged into `main` via pull request #4.
- Continuous integration runs the test suite then `ruff`. The initial merge left `main` failing
  the lint step; the fix was isolated into pull request #5 (`zoheb-ci-lint-fix`), which passes CI
  and is awaiting merge to return `main` to green. No behaviour changed — lint only.
- Data is never committed; the BiFold manifest (source, SHA-256, parse statistics) is.

---

## E.6 Remaining jobs

| # | Job | Blocks | Target |
|---|---|---|---|
| J1 | Merge pull request #5 so `main` is green again | team CI | immediate |
| J2 | Obtain the real BiFold dataset; run `ingest_bifold.py`; widen the lexicon to clear **≥90%** parse-or-reject | E2 gate, E4 supervision | Week 8 |
| J3 | **Freeze the DSL grammar** (tag v1) once parse evidence is in | H handoff | Week 8 |
| J4 | Wire demo frames into `vlm_dataset.frames_for`; train the Qwen2.5-VL LoRA on GPU; point `VLMSubgoalEmitter` at the adapter; show valid DSL for ≥1 dev procedure | E4 milestone | Week 9 |
| J5 | 298B: orientation control (`d_rot`), fold-line geometry, occlusion recovery, closed-loop execution | Model 3 completion | 298B |

**Dependencies.** Stream E is otherwise unblocked: E1–E4 need only the frozen landmark
*vocabulary*, not live perception. The downstream consumer of Stream E output is Model 3 itself
in 298B Phase 6; nobody else waits on these deliverables in 298A.

**Risks.** The two open risks are external: BiFold may parse below 90% on first contact
(mitigated by the explicit-reject path and a growable lexicon), and the Qwen2.5-VL training may be
GPU-constrained (mitigated by the low 298A bar — valid DSL for one procedure — and the scripted
emitter as a fallback).
