# ZUPA: Two-Semester Plan — Responsibilities by Student

**Planning baseline:** October 5, 2026. **Team:** five equally responsible students, A–E. **Status:** all work below is planned, not claimed complete.

Each phase has its own table: one row per student, with responsibilities, collaboration, a concrete handoff, and a deadline. The named student is accountable; a partner supplies bounded implementation, review, or validation support.

This reorganizes `ZUPA_Two_Semester_Plan_2026-10-05.md`; it does not replace its technical rationale, sources, or experimental safeguards. The detailed plan remains unchanged.

## 1. Scope and Continuing Ownership

**Fall target:** a reproducible monitored data pipeline, working towel-folding simulation, a reference method, one learned prototype with measured results, and five technically credible model proposals. **Spring target:** complete the five-condition comparison, evaluate the proposed verifier improvement, and conduct a limited physical-robot study.

Start with rectangular towels, two grasp points, fixed camera/table geometry, and new compositions of known folding skills. Additional garment types, arbitrary viewpoints, test-time learning, and a web application remain stretch work. Scope changes need advisor acknowledgement before splits are frozen.

| Student | Main responsibility | Fall 2026 outcome | Spring 2027 outcome | Primary backup |
|---|---|---|---|---|
| **A** | Data and perception | Acquisition, cleaning, EDA, perception, human-demo collection | Robust perception, physical sensor/data pipeline, domain-gap analysis | E for ingestion; B for calibration |
| **B** | Simulation, evaluation and execution infrastructure | Simulator, shared interfaces, metrics, trial runner and tests | Evaluation/statistics, physical robot adapter, experiment auditing | C for simulation/control; A for data audits |
| **C** | Reference methods and learned dynamics | Bounded DITTO reproduction and clearly named cloth adaptation | Compact dynamics model, demo-derived targets and MPC | B for control; D for reference integration |
| **D** | Demonstration-conditioned action policies | Ordered demo encoder and ACT prototype | Diffusion policy and controlled comparison with ACT | C for ACT integration; E for conditioning review |
| **E** | Data platform and hierarchical reasoning | Warehouse, monitoring, typed folding language and parser | Hierarchical policy, confidence-aware verifier and its ablation | A for warehouse; C for skills/control |

## 2. Semester 1 — Fall 2026

**Official submission deadlines from `rubric`:** Workbook 1 October 7; Progress Report 2 October 22; Workbook 2 November 11; final report and slides December 7. Submissions are due at 11:59 pm. The live presentation/demo is December 8, 9:00 am–noon. Team meetings are October 8 and November 12, 9:00–11:45 am.

The data pipeline deserves substantial effort: data sections contribute 18/45 raw final-report points; ingestion/transformation/warehouse/monitoring contribute 10/21.5 raw presentation/demo points. Raw points are not the same as syllabus percentage weights.

### F0. Workbook 1 and a Real Starting Point — October 5–7

**Objective:** submit a coherent plan backed by genuine small-scale extraction, cleaning and EDA. A proposed 10–20 episode pilot is a starting point, not a guarantee of rubric sufficiency.

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Obtain a permitted development sample; inspect modalities; extract, validate and clean it; produce initial EDA | E | Actual counts, examples, missing/corrupt-item log, EDA notebook and provenance | Oct 7 |
| **B** | Define measurable requirements, two-tool interface, work breakdown and task dependencies | C; all approve interface | Requirements-to-test matrix, WBS and dependency diagram | Oct 7 |
| **C** | Review baseline/prior work; classify related approaches; build a realistic schedule | D | Literature comparison, baseline reproduction specification, Gantt/PERT inputs | Oct 7 |
| **D** | Specify all five model inputs, outputs, training requirements and evaluation; define the shared ordered-demo interface | E | Five architecture proposals and evaluation outline | Oct 7 |
| **E** | Support extraction; create the acquisition manifest; specify warehouse/monitoring and resource needs | A | Rerunnable sample pipeline, checksum/source manifest, cost/specification table with unknowns labeled | Oct 7 |

**Phase gate:** Workbook 1 submitted with real evidence; ISA demonstration/session logistics confirmed. Do not fabricate absent action/depth measurements or claim promised downloads are complete.

### F1. Shared Foundation and Baseline Feasibility — October 8–22

**Objective:** a usable simulator, persistent pipeline and replayable scripted fold. DITTO and data work proceed independently where possible.

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Finish source adapter, quality rules and perception pilot; establish recording/consent procedure | E; B reviews schema | Validated development observations and recording protocol | Oct 22 |
| **B** | Bring up simulation; version two-tool actions and robot observations; build trial logging and frozen-weight checks | C | Random/scripted policies producing complete TrialRecords; reproducible smoke test | Simulator decision Oct 12; integration Oct 22 |
| **C** | Help B debug simulator/control; independently run a bounded original-DITTO reproduction spike | B; D reviews results | Scripted fold support and reproduction log with pinned configuration and deviations | Oct 22 |
| **D** | Implement ordered demo encoder, model adapter and training interface using small development fixtures | E | Tested demo-conditioning interface and executable training smoke example | Oct 22 |
| **E** | Persist datasets/episodes/quality/run metadata; implement idempotent reruns, quarantine and basic status reporting | A | Pipeline that reruns without duplicate records and visibly records bad inputs | Oct 22 |

**Phase gate:** one scripted towel fold replays; another student can run the smoke test; pipeline failure handling works. Progress Report 2 includes artifacts, realistic completion measures and decision minutes. Fixtures are interface tests, not empirical robot results.

### F2. Dataset Release and First Learned Path — October 23–November 11

**Objective:** deliver Workbook 2 with a real prepared dataset, source-to-warehouse demonstration, five proposals and early learned-policy evidence.

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Collect development demos; pair demos with different rollouts of the same procedure; group splits by episode/session; analyze coverage and missingness | B for simulation; E for storage | Versioned train/validation/test release for development procedures and an EDA report | Nov 11 |
| **B** | Generate/validate simulated episodes; harden evaluation; validate scoring on 30 development successes/failures; coordinate hardware requirements | A; C supports control | Scorer validation, automated trial execution, hardware specifications and quote package | Hardware specs Nov 5; evaluation Nov 11 |
| **C** | Finish reproduction report; explain mismatches; integrate clearly named cloth trajectory reference; help D connect ACT | D; B reviews evaluator compatibility | Reference results and identical evaluation entry point for reference and ACT | Nov 11 |
| **D** | Overfit a tiny set, validate on separate episodes, then run ACT rollouts; test actual human-demo conditioning | C; A supplies demos | Training curves, rollout artifact and evidence that demo input is used | Nov 11 |
| **E** | Finish warehouse lineage, SQL quality reports, retries and monitoring; implement typed DSL grammar/parser | A; D reviews conditioning | End-to-end pipeline demo; DSL/parser tests; explicit verifier improvement and ablation proposal | Nov 11 |

**Phase gate:** all six data sections have evidence; all five proposals explain architecture, data, compute, metrics and risks; baseline/ACT artifacts exist. Target 500–1,000 usable simulated development episodes only if pilot throughput supports it. Rehearse by November 10; A+B submit the hardware request by November 12.

### F3. Strengthen Results and Freeze Features — November 12–25

**Objective:** produce credible results and small feasibility artifacts without multiplying platforms or datasets.

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Improve measured perception failures; expand data only where coverage is missing; track hardware approval and workcell layout | B and E | Updated perception/quality report and recorded dataset version | Nov 25 |
| **B** | Automate experiment manifests, result aggregation and terminal-state recording; audit interventions, versions and metric consistency | A; model owners execute their runs | Reproducible experiment bundle and initial uncertainty/failure summaries | Nov 25 |
| **C** | Help stabilize reference/ACT integration; analyze reference failures; prototype compact dynamics from logged transitions if core work is stable | D; B reviews control | Reference analysis and a small dynamics prediction feasibility result | Nov 25 |
| **D** | Improve ACT on development-validation tasks; compare correct, shuffled and absent demos; export diffusion-ready conditioning/data interfaces | C; E reviews demo tests | Measured learned-policy results, checkpoint and learning curves | Rollout decision Nov 20; freeze Nov 25 |
| **E** | Demonstrate a small development video-to-subgoal/executor path; measure parse/order errors; harden warehouse recovery | D for representation; C for skills | Hierarchy feasibility artifact plus stable monitored pipeline | Nov 25 |

**Phase gate:** freeze features, data versions and checkpoints on November 25. The old 80% L0 success target is aspirational, not a guaranteed grade. If ACT is not working by November 20, use an accurately named simpler demo-conditioned behavior-cloning prototype and document the reduced claim.

### F4. Final Report, Reproduction and Demonstration — November 26–December 8

**Objective:** submit evidence-based work and demonstrate it reliably. No new simulator, model family, dataset source or device integration. No required lab work is scheduled for November 26–27.

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Write data/perception results; prepare raw-to-clean examples and dataset statistics; demonstrate ingestion/EDA | E reviews pipeline evidence | Data chapter, figures and ingestion demo segment | Draft Dec 1; rehearsal Dec 4 |
| **B** | Write evaluation/infrastructure results; reproduce release; audit claims and collect backup demo recordings | C reviews control; A reviews data | Evaluation chapter, reproducibility checklist and monitoring/recovery segment | Reproduction Dec 3; package Dec 6 |
| **C** | Write baseline reproduction/adaptation and failure analysis; demonstrate reference execution | D | Reference chapter with published-versus-observed comparison and reference demo | Draft Dec 1; rehearsal Dec 4 |
| **D** | Write learned-policy results and limitations; package checkpoints; demonstrate ACT or accurately named fallback | E | Learning curves, demo-conditioning comparison and learned-policy segment | Draft Dec 1; rehearsal Dec 4 |
| **E** | Write warehouse/hierarchy/improvement sections; demonstrate SQL, lineage, recovery and prototype status; coordinate artifact index | A | Pipeline chapter, hierarchy artifact and instructor-accessible evidence index | Draft Dec 1; package Dec 6 |

**Shared deadlines:** all drafts December 1; cross-reproduction December 3; timed rehearsal December 4; package freeze December 6; report/slides December 7; live demo December 8. Keep the repository private through 298B as the rubric requests; grant access without putting passwords in documents.

## 3. Semester 2 — Spring 2027

**All phase dates below are proposed internal milestones, not supplied 298B assessment deadlines.** Rebase them once the spring rubric arrives. The source plan uses January 27 as the instruction start, March 29–April 2 as recess and May 17 as the last instructional day. No essential work assumes winter-break labor.

### S0. Restart and Lock Scope — January 27–February 5

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Audit datasets/perception; inspect camera availability; identify human/simulation observation gaps | B and E | Data/perception readiness checklist | Feb 5 |
| **B** | Reproduce the fall release; map spring rubric; confirm workcell, equipment and safety-review process | A and C | Reproducible baseline environment and spring readiness decision | Feb 5 |
| **C** | Reproduce reference; audit transition data and profile compact dynamics training | B | Reference rerun and dynamics input specification | Feb 5 |
| **D** | Reproduce ACT; verify shared encoder; establish diffusion implementation baseline | E | ACT rerun and diffusion development baseline | Feb 5 |
| **E** | Reproduce pipeline and DSL tests; define hierarchy/verifier baseline; review spring backlog | A and D | Working hierarchy interfaces and prioritized work packages | Feb 5 |

**Phase gate:** clean replay on lab machines, rubric mapping and confirmed hardware availability. Do not silently assume December environments or dependencies still work.

### S1. Complete Models in Parallel — February 8–26

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Improve real-human demo perception and alignment; collect development recordings; calibrate sensor pipeline | B | Human-demo input path and calibrated development observations | Feb 26 |
| **B** | Harden runner; implement bounded robot adapter; commission no-cloth motion under lab approval | A; C supports control | Common evaluator and approved constrained execution interface | Feb 26 |
| **C** | Train compact dynamics; extract ordered targets from the single demo; implement bounded MPC/replanning | B; D/E support demo targets | Demo-conditioned dynamics/MPC policy running in simulation | Feb 26 |
| **D** | Train demo-conditioned diffusion using the ACT encoder/data contract; fix action feasibility and sampling budget | E; C reviews integration | Diffusion policy running through the same evaluator as ACT | Feb 26 |
| **E** | Implement demo-to-DSL policy, skill execution and confidence-aware subgoal verification; retain verifier-off configuration | A for perception; C for skills | Hierarchical policy and switchable verifier | Feb 26 |

**Phase gate:** five conditions execute on development scenes. MPC targets come from the demonstration, never from evaluator truth or a manually supplied held-out plan. Physical actions remain within approved commissioning procedures.

### S2. Integration and Development Pilots — March 1–12

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Test visibility, coordinate alignment and human/simulation domain gaps; audit coverage | B and E | Perception/domain-gap report and prioritized development fixes | Mar 12 |
| **B** | Create matched pilot manifests; profile runtime/compute; verify shared sensors, action limits and failure definitions | All model owners | Pilot report and feasible final experiment budget | Mar 12 |
| **C** | Test one-/multistep dynamics against a persistence reference; validate replanning and reference comparability | B | Dynamics error curves, MPC traces and failure examples | Mar 12 |
| **D** | Run matched-budget ACT/diffusion pilots; test correct/shuffled/no-demo inputs; measure sampling latency | E | Controlled action-head comparison and demo-dependence evidence | Mar 12 |
| **E** | Pilot verifier-on/off; measure DSL validity, order errors and retry cost; validate skill grounding | C and A | Hierarchy ablation pilot and ordering/failure analysis | Mar 12 |

**Phase gate:** comparable method interfaces and a recorded failure taxonomy. Select hardware method(s) using development data, before final test results are visible.

### S3. Close Development and Freeze Evaluation — March 15–26

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Finish perception QA and physical development data; manage sealed test media and access records | B | Versioned perception/data release and documented test custody | Mar 26 |
| **B** | Audit splits/metrics; finalize matched manifests; freeze evaluation; demonstrate scripted physical folding with A | A and C | Locked protocol, hash manifest and physical readiness decision | Mar 26 |
| **C** | Freeze dynamics, reference and planner settings; finish any development-only controller assistance | B; D/E review target extraction | Frozen models/planner and evidence no hidden test goals are supplied | Mar 26 |
| **D** | Freeze encoder, ACT/diffusion weights, sampling and preprocessing; package inference entry points | E | Reproducible frozen policy packages and state-hash checks | Mar 26 |
| **E** | Freeze grammar, prompts, hierarchy, verifier and skill settings; check absence of manual held-out plans | C and A | Matched verifier-on/off releases and frozen inference configuration | Mar 26 |

**Phase gate:** all task-specific physical adaptation and model/configuration tuning stop before final evaluation. Grammar and split membership are public definitions; final test media, initial states, annotations and outcomes are sealed. There is no required work during March 29–April 2 recess.

### S4. Main Simulation Study — April 5–16

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Audit data integrity; conduct blinded failure labeling; flag missing/corrupt artifacts without tuning methods | B | Annotation/quality report and complete failure evidence | Apr 16 |
| **B** | Coordinate locked manifests; audit run completeness; aggregate paired results and uncertainty | A; model owners run allocations | Main comparison tables, per-procedure results and audit trail | Apr 16 |
| **C** | Execute reference and MPC allocations; retain failures/timeouts; investigate validity issues without selective tuning | B | Complete reference/MPC records and runtime/failure summaries | Apr 16 |
| **D** | Execute ACT/diffusion allocations and agreed seed-replication subset; retain all outcomes | B and E | Complete ACT/diffusion records and compute/checkpoint disclosure | Apr 16 |
| **E** | Execute hierarchy allocations and preregistered verifier-off ablation; maintain pipeline reliability | B and A | Matched hierarchy results including retry/action costs | Apr 16 |

**Phase gate:** locked primary results, full failure accounting and no outcome-driven retuning. A genuine software-validity fix is versioned, disclosed and rerun uniformly for affected conditions.

### S5. Physical Validation and Focused Robustness — April 19–30

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Deadline |
|---|---|---|---|---|
| **A** | Operate the approved sensor/data setup with B; log all physical attempts; score videos under the fixed protocol | B and E | Physical observations, attempt log and blinded labels | Apr 30 |
| **B** | Conduct supervised bounded execution; audit routine calibration/safety checks; aggregate physical results separately from simulation | A; C supports diagnosis | Physical reference-versus-selected-method report | Apr 30 |
| **C** | Analyze frozen-controller/MPC/reference failures; run allocated perturbation cases; help diagnose control feasibility | B and E | Control/perturbation analysis without test-time adaptation | Apr 30 |
| **D** | Support deployment of selected frozen checkpoint; analyze policy/domain-gap behavior and uncertainty | B; relevant selected-method owner | Frozen-policy execution evidence and transfer limitations | Apr 30 |
| **E** | Label recovery/failure stages; run targeted hierarchy/robustness allocations; audit interventions and retries | A and C | Recovery/ablation report and intervention accounting | Apr 30 |

**Phase gate:** targeted physical and robustness evidence. S5 is execution/analysis, not new adaptation. Preselect one familiar procedure and one withheld composition; if only familiar procedures are feasible, label the result seen-procedure transfer rather than unseen-procedure acquisition.

### S6. Synthesis and Final Delivery — May 3–14

| Student | Individual responsibilities | Partner / reviewer | Required deliverable | Internal deadline |
|---|---|---|---|---|
| **A** | Write final data/perception/domain-gap findings; package examples and contribution evidence | E | Data chapter, dataset documentation and physical-perception figures | May 14 |
| **B** | Write experimental methods/statistics; audit limitations, exclusions and reproducibility | A and C | Evaluation chapter, comparison tables and complete reproduction instructions | May 14 |
| **C** | Write reference/dynamics/MPC findings and control failure analysis | D | Reference/model-based chapter and reproducible method artifacts | May 14 |
| **D** | Write ACT/diffusion comparison, demo dependence and training/compute disclosure | E | Action-policy chapter and frozen checkpoints/configurations | May 14 |
| **E** | Write hierarchy/verifier/pipeline findings; compile artifact index and help assemble presentation | A and B | Hierarchy/platform chapter, ablation results and evidence index | May 14 |

**Phase gate:** report, slides/poster, recorded demo, private reproducibility archive and individual contribution record. Move these internal targets earlier if the actual 298B deadlines require it.

## 4. Parallel Work and Handoffs — By Person

| Student | Can start independently | Work requiring collaboration | Main handoff | Dependency / safeguard |
|---|---|---|---|---|
| **A** | Source inspection, ingestion, EDA, consent planning | A+E pipeline; A+B camera alignment | Validated observations, demo records and perception versions to C/D/E | Never fabricate missing modalities or leak sealed test data |
| **B** | Simulator compatibility, contract tests, evaluator design | B+C execution adapter; A+B hardware | Stable environment/evaluation interface to every method owner | Scorer perfection does not block raw ingestion; expensive training waits for a stable contract |
| **C** | Original DITTO reproduction and literature | B+C simulation; C+D reference/ACT; C+E primitive semantics | Named reference and dynamics/control artifacts | Timebox reproduction; it must not block other streams |
| **D** | Demo encoder interface and training fixtures | C+D integration; D+E representation and conditioning tests | Shared ordered demo encoder to diffusion and compatible consumers | Real training needs valid paired demo/rollout data; mocks are not results |
| **E** | Warehouse design, monitoring, DSL grammar | A+E data; D+E demo interpretation; C+E skills | Versioned data views, DSL and verifier configurations | Hierarchy needs perception/grounding; no manually authored held-out inference plans |

**Critical paths:** usable sample → cleaning → warehouse → evidence; simulator + demo perception → paired data → learned policy → evaluation; hardware availability → calibration → scripted control → development adaptation → frozen physical study.

## 5. Experimental Responsibility and Evidence — By Person

| Student | Evaluation ownership | Required evidence | Non-negotiable control |
|---|---|---|---|
| **A** | Split integrity, perception, human-demo validity and annotation | Counts, visibility/missingness, group splits, calibrated examples, blinded labels | Keep final test content separate; simulator truth is not silently available to policies |
| **B** | Matched trials, scoring, uncertainty, timing and completeness | Same initial-state/demo keys; reconciled IoU thresholds; success/failure validation; full trial records | Hash frozen models/configs; report all failures and distinguish training seeds from scene seeds |
| **C** | Reference fidelity, dynamics and MPC | Reproduction deviations; prediction errors; demo-derived targets; planning/runtime traces | Clearly name cloth adaptation; never use evaluator goals for MPC |
| **D** | ACT/diffusion and demonstration dependence | Correct/shuffled/no-demo comparison; shared encoder/data; sampling/runtime and pretrained-model disclosure | No oracle candidate selection or test-time fitting; disclose differences in pretraining |
| **E** | Hierarchy and proposed innovation | DSL validity/order; verifier-on/off paired outcomes; retry/action costs | Same action/time budget in both variants; no test-driven grammar/prompt edits |

| Proposed experiment | Allocation / owner | Target size | Qualification |
|---|---|---:|---|
| Main simulation comparison | B coordinates; C/D/E execute; A audits | 1,200 episodes | 5 methods × 4 local suites × 3 procedures per suite × 20 matched trials |
| Focused disturbances | B coordinates allocations across method owners | 150 episodes | 5 methods × 3 disturbances × 10 matched cases |
| Verifier-off comparison | E executes; B audits | 60 extra episodes | Same 3 withheld procedures × 20 trial keys as verifier-on hierarchy |
| Initial simulation budget | All above | 1,410 episodes | Excludes additional training-seed replication and demo-conditioning ablations; profile first |
| Physical comparison | A+B execute; C/D/E support selected methods | 40 attempts | 2 preselected procedures × 2 methods × 10 attempts; safety/throughput gated |

L0 = reserved familiar-procedure executions; L1 = initial-pose shift; L2 = towel size/material or appearance shift; L3 = withheld composition. These are proposed local suites, not a universal external standard. Report physical familiar/withheld results separately; one hardware-held-out composition is not broad generalization evidence.

## 6. Hardware Transition — By Person

| Student | Preparation and commissioning | Physical-study responsibility | Key checkpoint |
|---|---|---|---|
| **A** | Camera specification, observation alignment, recording protocol, development-only real data | Capture/quality-check every attempt; label perception failures | Specifications Nov 5; sensing ready before Mar 26 |
| **B** | Reachability/control requirements, procurement coordination, safety review, robot adapter | Supervised execution, fixed protocol and result integration | Request Nov 12; availability Feb 5; scripted fold Mar 26 |
| **C** | Assist constrained control, skills and reference integration before freeze | Diagnose control/reference/MPC failures without adapting to test outcomes | Controller/model settings frozen Mar 26 |
| **D** | Package selected learned-policy inference and observation normalization | Support frozen checkpoint deployment and domain-gap analysis | Policy selection on development data; freeze Mar 26 |
| **E** | Validate skill/verifier interfaces and recovery logging; maintain artifact pipeline | Audit retries, interventions and outcome labels | Recovery behavior frozen Mar 26; evidence by Apr 30 |

Prefer supported lab equipment. Do not assume two grasp points in simulation automatically transfer to reachable physical poses. All task-specific adaptation finishes before March 26; routine predeclared safety/calibration checks are logged. If hardware is late, preserve the simulation study and explicitly narrow the physical claim.

## 7. Risk Actions — By Person

| Student | Trigger | Required response | Work protected |
|---|---|---|---|
| **A** | No usable external sample by Oct 6; no aligned human-demo path by Nov 11 | Use genuinely available permitted data; prioritize fixed-rig recordings; label synthetic/sim-only results accurately | Graded pipeline and eventual human-video claim |
| **B** | Simulator unavailable Oct 12; scripted physical fold unavailable Mar 26 | Make one advisor/lab-supported platform or scope decision; narrow physical study if needed | Main data/model work and simulation comparison |
| **C** | Reproduction consumes its bounded spike | Document deviations and retain a clearly named adaptation; help integration rather than indefinite dependency repair | ACT and shared evaluation progress |
| **D** | No complete learned rollout by Nov 20 | Reduce model complexity/task breadth; demonstrate an accurately named conditional behavior-cloning prototype | Genuine December model evidence |
| **E** | Pipeline unstable Nov 25; hierarchy/verification too broad in spring | Pause stretch work; stabilize recovery/storage; simplify parser/model while preserving declared experiment | High-value pipeline marks and interpretable ablation |

Shared rule: if the February 26 completion gate fails, approve reduced scope explicitly. A failed model result is reportable; a non-running method is not an evaluated method. After final test exposure, validity fixes require disclosed, uniform reruns—not selective retuning.

## 8. Equal Accountability, Reporting and Weekly Rhythm

| Student | Main report/demo contribution | Recurring review duty | Weekly capacity assumption | Evidence of individual work |
|---|---|---|---|---|
| **A** | Data/perception, ingestion, EDA, physical observations | Review E’s data lineage and quality outputs | 12 hours | Artifact, tests/validation, figure/number, documented decisions |
| **B** | Interfaces, simulation, evaluation/statistics, execution | Audit method comparability and run completeness | 12 hours | Artifact, tests/validation, figure/number, documented decisions |
| **C** | Reference reproduction, cloth adaptation, dynamics/MPC | Review B’s control assumptions and D’s integration | 12 hours | Artifact, tests/validation, figure/number, documented decisions |
| **D** | Demo encoder, ACT/diffusion, learning and generalization | Review C’s method comparisons and E’s conditioning | 12 hours | Artifact, tests/validation, figure/number, documented decisions |
| **E** | Warehouse, monitoring, hierarchy/verifier | Review A’s processing and D’s demo-dependence checks | 12 hours | Artifact, tests/validation, figure/number, documented decisions |

The 12-hour assumption allocates 6 hours primary implementation, 2 pairing/review, 1 evidence/reporting and 3 reserve. Adjust scope if actual capacity is lower. Rotate release coordination A→B→C→D→E; do not make B run everyone’s experiments or E write everyone’s documentation.

**Definition of done:** reviewed code, relevant checks executed, rerunnable command, recorded environment/data versions, saved actual results, updated documentation and a successful handoff to a non-author. Meeting minutes record attendance, decisions, issue owner/date and evidence resolving previous issues. Every student presents; preserve unsuccessful experiments and disclose checks not run.

## 9. Reference and Tracking Notes

| Item | Location / interpretation |
|---|---|
| Detailed technical plan and research sources | `ZUPA_Two_Semester_Plan_2026-10-05.md`, especially sections 3, 9 and 15 |
| Official fall requirements and deadlines | Project-root `rubric`; availability/lock dates are not due dates |
| Spring deadlines | Internal proposals until the 298B syllabus is provided |
| Numerical targets | Planning targets, not completed results, promised grades or universal statistical guarantees |
| Status tracking | Planned → In progress → Review → Verified; mark Blocked explicitly |
| Original plan | Preserved unchanged; this file is its per-person, per-phase tabular companion |
