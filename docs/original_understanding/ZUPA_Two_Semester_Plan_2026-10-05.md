# ZUPA: Two-Semester Delivery and Research Plan

Prepared October 5, 2026. Proposed plan for five equally responsible MSc data science students, A–E. This is a clean-slate execution plan, not a claim that the existing scaffold or previously described work has been completed. Existing source files and historical documents remain unchanged.

## 1. Executive decision

Fall 2026 should deliver a reproducible data pipeline, a working simulation benchmark, a baseline, one complete demonstration-conditioned learned-policy prototype, and technically credible proposals/prototypes for the other families. Spring 2027 should complete the five-condition comparison, test the proposed improvement, and validate a limited subset on physical hardware. Do not attempt five production-quality policies, several simulators, all garment types, and a hardware deployment before December.

Core research question: how do different policy representations transfer a single demonstration of a previously withheld folding composition into execution without test-time model updates? Restrict the initial claim to new compositions of known manipulation skills, not acquisition of arbitrary new physical skills.

Core testbed: small rectangular towels, a fixed table, two grasp points, controlled camera geometry, and a small vocabulary of fold operations. Shirts, sleeves, hoods, arbitrary camera viewpoints, online adaptation, episodic memory, and a public application are extensions. This is an explicit proposed revision to the current garment scope, requiring advisor acknowledgement before experimental splits are frozen.

### Delivery tiers

| Tier | Fall endpoint | Spring endpoint |
|---|---|---|
| Protected minimum | Real extraction/cleaning/EDA; persistent, monitored pipeline; simulated scripted reference; one learned prototype with measured results; all five method proposals | Complete reproducible core simulation study; explicit account of any failed method; bounded physical validation if approved hardware is available |
| Full target | DITTO reproduction attempt and cloth reference; demo-conditioned ACT; small hierarchy/dynamics/diffusion feasibility artifacts | Five runnable conditions; withheld-procedure evaluation; three perturbation types; innovation ablation; selected learned method versus reference on hardware |
| Stretch, only after target | None that threaten December delivery | More garments, remaining perturbations, additional hardware methods, VLM tuning, web UI, publication submission |

A negative model result can satisfy a research objective. A non-running method cannot be presented as an evaluated method, and reduced scope must be approved rather than silently relabeled.

## 2. Assessment facts and dates

Source: local `rubric`, especially lines 218–369, 373–666, 668–809, and 811–886. The availability/lock dates are not the submission deadlines.

| Date, 2026 | Official deliverable/event | Raw rubric points | Plan implication |
|---|---|---:|---|
| October 7, 11:59 pm | A4 Workbook 1 | 15 | Requirements, WBS, realistic Gantt/PERT, resources, literature; genuine small extraction/cleaning/EDA demonstration |
| October 8, 9:00–11:45 am | Team meeting 1 | — | Resolve scope, contribution expectations, warehouse interpretation and access issues |
| October 22, 11:59 pm | A5 Progress Report 2 | 5 | Evidence-backed status plus meetings, blockers, decisions and resolution history |
| November 11, 11:59 pm | A6 Workbook 2 | 12 | Six data sections, five model proposals with at least one proposed improvement, architecture/evaluation, source-to-warehouse demonstration |
| November 12, 9:00–11:45 am | Team meeting 2 | — | Demonstrate pipeline and early model results; approve spring scope |
| December 7, 11:59 pm | A7 Final report | 45 | Reproducible data and model-support/evaluation evidence, not just a future plan |
| December 7, 11:59 pm | A8 Slides submission | 21.5 for presentation/demo rubric | Submit rehearsed slides and accessible artifacts |
| December 8, 9:00 am–noon | Conference-day presentation/demo | Included above | Working pipeline and prototypes with some results |

The previous December 12 target is too late. The syllabus lists the abstract presentation on September 10; do not assume the Workbook 1 abstract-presentation row means another event on October 7. Confirm credit/session logistics, without delaying other work.

Raw Canvas assignment points and syllabus weights differ: workbooks are stated as 20% and presentation as 15%, despite raw totals of 27 and 21.5. Do not sum raw points into a course grade. Confirm the actual Canvas assignment-group weighting.

Spring course-specific deadlines are not in the supplied rubric. SJSU instruction starts January 27, 2027; recess is March 29–April 2; last instruction is May 17 [R1]. Spring dates below are internal targets, to be rebased when the 298B syllabus arrives. No essential deliverable assumes winter-break labor.

### What the points imply

- A7 data sections 3.1–3.6 contribute 18/45 raw points; model proposal/support/comparison/evaluation sections contribute 12/45.
- A8 ingestion, transformation, warehouse and monitoring contribute 10/21.5 raw points; model prototyping/results contributes 3/21.5.
- A6 asks for five or more model proposals and at least one innovative/improved proposal. It does not explicitly require five mature policies in November.
- A7 adds nonfunctional requirements, stakeholder/business requirements and KPIs. Add these to the existing functional/AI/data requirements rather than simply copying Workbook 1.
- The rubric does not specify equal model ownership or individual scoring weights. The proposed contribution system below supplies evidence of equal accountability without inventing grading rules.

## 3. Research findings and design changes

### 3.1 Narrow the novelty claim

Foldsformer already studies demonstration-conditioned multi-step cloth manipulation and sim-to-real transfer [R2]. Therefore, one-demo folding alone is not a novelty claim. Proposed contribution: a controlled withheld-composition benchmark plus a confidence-aware progress verifier for the hierarchical method. The verifier checks whether a subgoal was achieved, then continues, retries within a fixed budget, or aborts. Compare identical hierarchy/executor configurations with versus without verification. This is a candidate improvement, not a claim of first-ever novelty or guaranteed superiority.

### 3.2 Use existing methods, but budget for the missing demo interface

Original ACT and Diffusion Policy provide useful action-prediction foundations, but their original inputs are not automatically an unfamiliar human demonstration [R3,R4]. D owns a shared ordered demonstration encoder and the conditioning changes for both methods. Pair a development demonstration with a different rollout of the same procedure; do not train only on an episode conditioning on itself. Preserve temporal order rather than only a pooled final-image embedding. Test correct, shuffled and absent demonstrations.

### 3.3 Bound baseline reproduction

The DITTO repository provides the Table II evaluation command but warns about segmentation scripts and documents differences from the paper in splits/metrics [R5]. C gets a bounded reproduction package, not an unlimited project-wide blocking gate. Record commit, configuration, inputs, published and reproduced values, runtime and deviations. Use supplied preprocessing when needed and identify it.

The paper reports trajectory pseudo-errors and a 79% successful-warping result over more than 150 robot executions; this is not a garment-folding task-success rate [R6]. Correct the local claim that all real-robot results are merely qualitative. Call a substantially changed cloth implementation DITTO-adapted, not an exact reproduction.

### 3.4 Use one simulator

SoftGym has a relevant folding environment but its documented build stack is old; the official repository offers Docker guidance [R7]. B+C run one short compatibility spike on the actual Linux lab GPU. Use a pinned simulator worker separate from the modern training environment if necessary. By October 12, either retain a working SoftGym setup or make one advisor/lab-supported replacement decision. Do not build two backends simultaneously or start a custom cloth engine.

Stock ClothEnv uses a rectangular grid and defaults to two pickers [R8]. Starting with towels is therefore the minimum viable benchmark, not evidence that arbitrary garments already work.

### 3.5 Fix the common interface before expensive collection

The current local Action describes one gripper, while the intended setup needs two. The current Obs also lacks robot/tool state, and Demo reuses a schema requiring calibrated RGB-D for every frame. Replace this with a versioned contract:

- DemoFrame: RGB, timestamp, optional depth/calibration, explicit modality/validity flags; inferred masks/landmarks have confidence.
- RobotObs: sensor observations, two measured tool positions, gripper states, calibration, timestamp and visibility masks.
- Action: two bounded table-frame tool translations plus grasp/release commands at a fixed control interval; keep orientation constrained initially. The robot adapter handles reachable poses and joint commands.
- TrialRecord: initial scene key, demonstration identifier, executed actions, terminal observation, metrics, timing, interventions, safety aborts, model/config/data hashes and environment version.
- Ground-truth particle coordinates and expert stage labels are evaluator/training privileges, not secretly exposed policy inputs.

Human-video coordinates require camera/table alignment and normalization to the robot workspace. Targets cannot be copied directly between unrelated image planes. Test transforms, units, left/right identity and missing modalities.

### 3.6 Avoid an external-data critical path

Flat’n’Fold provides real human/robot demonstrations, but its institutional release is roughly 2 TB with access arranged by request [R9]. VR-Folding is Unity/VR data with simulated garment/hand information, not interchangeable with real human demonstration videos [R10]. BiFold is a useful language/folding resource, but verify exact released modalities and data terms before adoption [R11].

Choose one small usable external development slice first. Simulator rollouts supply controllable action supervision. Collect a modest fixed-rig human-demonstration set under institutional consent/approval procedures. Do not assume human hand coordinates are executable robot joint actions or label synthetic demonstrations as real human video. Broader source ingestion is optional until the core loader works.

### 3.7 Do not build a giant world model

C implements a compact predictor over estimated cloth features/landmarks and tool state, followed by short-horizon sampled MPC. C, supported by D/E, also implements single-demo extraction of ordered target states/subgoals and progress alignment; these targets define the MPC objective. The planner must never read the evaluator target, a manual held-out plan or the semantic procedure ID. AdaFold is relevant prior art for learned cloth dynamics with feedback planning [R12]. Predicting full realistic videos is out of scope.

### 3.8 Make the data platform a real deliverable

Use immutable media/arrays in shared lab storage, versioned Parquet metadata, and DuckDB tables/views for SQL inspection; DuckDB supports querying and writing Parquet [R13]. This is a proposed small research warehouse/lake design, not a requirement to purchase a cloud warehouse. Obtain ISA agreement on this interpretation on October 8. Keep a replaceable storage adapter if a specific platform is mandated.

## 4. Five students: continuing ownership and pairing

| Student | Fall primary responsibility | Spring primary responsibility | Backup/support |
|---|---|---|---|
| A | Data acquisition, provenance, cleaning, EDA, perception and human-demo collection | Perception/domain-gap analysis; physical data/camera calibration; blinded failure annotation | E backs up ingestion; B backs up calibration |
| B | Simulator, shared contract, evaluation harness, success validation, automated tests | Evaluation protocol/statistics and physical robot adapter; audit all experiment runs | C backs up simulator/control; A backs up metric/data audits |
| C | Bounded DITTO reproduction and cloth trajectory reference; help B with simulator bring-up | Compact dynamics model + MPC; maintain frozen reference | B backs up controller; D backs up baseline integration |
| D | Ordered demo encoder, demo-conditioned ACT, training/checkpoint conventions | Diffusion policy using the same demo representation; controlled ACT/diffusion comparison | C supports ACT during fall; E reviews conditioning/ablation code |
| E | Warehouse/pipeline monitoring; typed fold DSL, deterministic parser and skill specification | Hierarchical demo-to-subgoal model and confidence-aware verification; pipeline maintenance | A backs up warehouse; C supports skill/controller integration |

Pair work is bounded: two people jointly design/debug difficult interfaces, then separate into implementation and tests/validation. Do not put two names on every ticket without one accountable owner.

| Pair | Work package | Exit artifact |
|---|---|---|
| A+E | Ingest → cleaning → warehouse | Repeatable pipeline and SQL quality report |
| B+C | Simulator and two-tool action adapter | Replayed scripted fold with complete TrialRecord |
| C+D | Reference/ACT integration after baseline spike | Identical eval invocation for both conditions |
| D+E | Demonstration representation and hierarchy grounding | Documented ordered-demo interface and shuffled-demo tests |
| A+B | Spring sensors, perception and physical execution | Calibrated observation stream and supervised bounded execution |
| C+E | Shared primitive semantics and recovery diagnostics | Skill tests, predicted-versus-observed traces, no hidden test labels |

B owns evaluation standards, not every experiment. Each model owner runs their own assigned manifest through the locked runner; B audits completeness and merges results. Every student owns a report subsection, a technical artifact, a regression test and a demo segment. Rotate release coordination A→B→C→D→E.

### Capacity assumption

Plan on 12 hours/student/week until corrected: 6 hours primary implementation, 2 hours pairing/review, 1 hour evidence/reporting and 3 hours reserve. This gives roughly 540 gross team-hours over nine remaining fall weeks, with about 405 deliberately committed. Reserve absorbs learning, GPU queues, holidays and integration. If sustained availability is below 8 hours/student/week, cut stretch work and reduce model depth; do not pretend unchanged scope remains feasible.

## 5. Fall phases and acceptance gates

All rows start as Planned. Targets below are proposed engineering acceptance criteria, not instructor-promised grades or already achieved results.

### F0 — October 5–7: protect Workbook 1 and establish a real starting point

A+E obtain a small permitted development sample and run actual extraction, format checks, cleaning and EDA. Use what is available, not a promised 80 GB download. A 10–20 episode pilot is a proposed starting size, not a rubric sufficiency guarantee. If action/depth labels are absent, report their absence; do not synthesize measurements for plots.

B writes the measurable contract, requirement-to-test matrix and WBS/dependencies. C covers baseline literature and a realistic schedule; D covers five model architectures, input/output and evaluation; E covers resource/software/data costs with retrieved quotes or clearly marked unknowns. All contribute sources and review a second section.

Evidence: input/output counts, corrupt-item log, example frames, four useful real EDA plots, notebook that reruns, and a manifest identifying license/source/checksum. Demonstrate decoding and cleaning honestly; advanced segmentation is not a prerequisite for this first data demonstration.

Gate F0: Workbook 1 submitted October 7; pipeline evidence attached; ISA demonstration/session logistics confirmed. No fake completion percentages. A4 uses `T4.A4.docx` for Team 4.

### F1 — October 8–22: shared foundation and baseline feasibility

- A: complete source adapter, quality rules, perception pilot and consent/recording protocol.
- E: persist `datasets`, `episodes`, `quality_checks` and `pipeline_runs`; add idempotent reruns and an initial CLI status report.
- B+C: resolve simulator compatibility by October 12; implement constrained two-tool adapter, deterministic scene manifests and scripted one-fold reference. C starts the independent DITTO reproduction spike without waiting for learned perception.
- D: implement model adapter, ordered demo encoder and training loop using small development fixtures; never report fixture/mock performance as robot results.
- B: build random/scripted policy integration tests; make checkpoints/configuration read-only in evaluation and hash model state before/after inference.

Gate F1, October 22: random and scripted agents emit complete records; at least one replayable scripted towel fold works; pipeline runs twice without duplicated rows; bad input is quarantined visibly; smoke runs on another student’s account. Progress Report 2 includes actual results, denominator-based status and decision minutes. Metric calibration can use development episodes; its perfection does not block raw-data ingestion.

### F2 — October 23–November 11: data release and first learned path

- A+B: collect development demos, create paired demo/rollout training examples and generate an initial quality-controlled simulation set. Aim for 500–1,000 usable development episodes if measured generation throughput supports it, with small pilot batches first.
- A: group splits by recording session/garment/demonstrator as appropriate, not random video frames. Add missingness, visibility, duration and action distributions. Prepare a genuine train/validation/test release for development procedures; distinguish this from the sealed unseen-procedure study.
- E: finish raw→processed→warehouse lineage, SQL reports, retries, failure records and monitoring. B reviews integrity and leakage checks.
- C: finalize a reproducibility report, explain deviations and integrate the cloth trajectory reference. End open-ended dependency repair.
- D+C: train ACT progressively: overfit a tiny set, validate on separate episodes, then run short simulated evaluations. Test real human-demo conditioning on development tasks before claiming cross-embodiment transfer.
- E: implement typed DSL grammar and parser from development examples; script-level known plans are executor tests, not evidence of successful video understanding.
- A+B: finalize reachable hardware specifications and quotes by November 5, then submit the procurement request by November 12.
- B+A: manually score 30 development rollouts containing both successes and failures; validate metric agreement, disagreement types and false-success cases. Target ≥90% agreement and inspect errors rather than merely reporting the percentage.

Gate F2, November 11: reproducible dataset version, source-to-warehouse demonstration, five complete model proposals, explicit innovation/ablation, baseline results and an ACT training/rollout artifact. Each proposal states data requirements, compute, failure risks and metrics. Submit `T4.A6.docx`. November 11 is a campus holiday in the university calendar, so rehearse the demo by November 10 [R1].

### F3 — November 12–25: strengthen results, not infrastructure breadth

- D+C: improve and evaluate the ACT prototype on development-validation tasks; produce learning curves, failure examples and a correct/shuffled/no-demo comparison.
- A: improve measured perception failures and expand data only where coverage is missing. Approximately 2,500 episodes is a conditional capacity target, not a scientifically required count.
- B: automate manifest execution and report generation; add terminal-state persistence, environment/config hashes, intervention accounting and basic confidence intervals.
- E: demonstrate video→subgoal parsing on development examples where feasible, with parse/ordering metrics; finish a small hierarchy/executor integration.
- C: produce the first one-step/multistep dynamics baseline from already logged transitions. D exports a diffusion-compatible dataset/conditioning smoke example; full diffusion training is a spring commitment.
- A+B: track the already-submitted hardware request, obtain approval and prepare the camera/workcell layout with lab staff. Do not let delivery block December.

Gate F3, November 25: all fall results rerun from manifests; freeze features and dataset/checkpoint versions. One learned policy is end-to-end with some measured results; successful and failed rollouts are both retained. The old ≥80% L0 goal remains an aspirational development target, not a grading guarantee or reason to hide failures. If ACT is not operational by November 20, demonstrate a smaller demo-conditioned behavior-cloning prototype, label it accurately and retain ACT as spring work.

### F4 — November 26–December 8: evidence, report and reliable demonstration

November 26–27 are not scheduled as required lab-work days [R1]. No new model family, simulator, data source or device integration starts now.

All students write from saved artifacts, not memory. A owns data/perception results; B owns experimental protocol/statistics; C owns reproduction/reference; D owns learned-policy results; E owns platform/hierarchy/improvement. Rotate editors; everyone cross-reviews one other section.

December 1: full report draft and pipeline/model demo recording. December 3: another student reruns each major artifact from the instructions. December 4: complete timed rehearsal and backup playback. December 6: internal submission package freeze. December 7: final report and slides submitted. December 8: live presentation/demo.

Gate F4: show ingestion, transformation, SQL warehouse, monitoring/failure recovery and model results. Report a model/status matrix distinguishing implemented, tested, partially implemented and planned work. Keep instructor-accessible backups and obey data licenses. The rubric asks the repository to remain private through 298B: use collaborator access, never embed passwords in reports.

## 6. Fall Gantt-style work plan

| Work package / owner | Oct 5–7 | Oct 8–22 | Oct 23–Nov 11 | Nov 12–25 | Nov 26–Dec 8 | Initial status |
|---|---|---|---|---|---|---|
| WP1 Data/perception — A, E support | Sample | Loader/QA | Versioned release | Targeted improvements | Results/evidence | Planned |
| WP2 Warehouse/monitoring — E, A support | Manifest | Persistent pipeline | Full demonstration | Harden/reports | Rehearsal | Planned |
| WP3 Sim/harness — B, C support | Contract | Bring-up/integration | Metrics/automation | Run manifests | Freeze/replay | Planned |
| WP4 DITTO/reference — C, D support | Literature | Bounded reproduction | Cloth integration | Analysis/dynamics pilot | Evidence | Planned |
| WP5 Demo encoder/ACT — D, C support | Architecture | Interface/fixtures | First training/rollouts | Main fall model results | Freeze/report | Planned |
| WP6 Hierarchy — E, D support | Proposal | Grammar | Parser/skill tests | Small prototype | Report | Planned |
| WP7 Hardware readiness — A+B | Inventory | Requirements | Quotes/reachability | Approval/procurement | No critical dependency | Planned |
| WP8 Assessment/reproducibility — all | A4 | A5 | A6 | Drafts | A7/A8 | Planned |

## 7. Spring phases: internal dates, not invented course deadlines

Recheck the 298B rubric during the first week. Keep May 10–14 as an internal delivery buffer and move earlier if course deadlines require it.

| Phase / date, 2027 | A | B | C | D | E | Exit gate |
|---|---|---|---|---|---|---|
| S0 Jan 27–Feb 5: restart and scope lock | Audit data/perception; inspect cameras | Reproduce fall release; hardware inventory and lab safety review | Reproduce reference; profile dynamics data | Reproduce ACT; establish diffusion baseline | Reproduce pipeline/DSL; hierarchy baseline | Clean replay on lab machines; spring rubric mapped; hardware availability decision |
| S1 Feb 8–26: parallel model completion | Human-demo/perception robustness; development recordings | Evaluation runner; bounded robot adapter with A | Compact dynamics predictor, then short-horizon MPC | Demo-conditioned diffusion; preserve shared ACT encoder | Video-to-DSL model, verifier and skill execution | All five conditions run on development scenes; actual real-video interface demonstrated; hardware dry-run only after approval |
| S2 Mar 1–12: integrate and pilot | Human/sim domain-gap and visibility tests | Paired pilot manifest and runtime estimates | Multistep prediction/replanning validation | ACT/diffusion matched-budget pilots | Hierarchy ablation pilot and ordering errors | Same sensors/actions/budgets; pilot failure taxonomy; select hardware methods on development data |
| S3 Mar 15–26: development closure | Final perception/recording QA | Audit splits, metrics, freeze protocol | Freeze dynamics/planner configuration | Freeze encoder/checkpoints/sampling | Freeze grammar/prompts/verifier; check no manual test plans | March 26 model/config/evaluation freeze; sealed test input prepared; scripted physical fold gate |
| Mar 29–Apr 2 | Recess | Recess | Recess | Recess | Recess | No required student work scheduled |
| S4 Apr 5–16: main simulation study | Data integrity/blinded labels | Coordinate manifest; audit completeness/statistics | Run reference and MPC allocations | Run ACT and diffusion allocations | Run hierarchy and preregistered ablation | Primary locked results, all failures/timeouts retained, no result-driven retuning |
| S5 Apr 19–30: physical validation and targeted robustness | Operate/calibrate and log with B | Supervised physical execution; integrate results | Frozen-controller error analysis; perturbation allocations | Deploy selected learned checkpoint; uncertainty analysis | Verification/failure labeling and targeted ablations | Small physical comparison complete; all changes from sim training disclosed |
| S6 May 3–14: synthesis and delivery | Dataset/perception chapter | Statistical/evaluation chapter | Reference/MPC chapter | ACT/diffusion chapter | Hierarchy/pipeline chapter | Reproducible final report, poster/slides/video, contribution log, private archive |

Physical work begins with workcell/procurement planning in fall and development commissioning early in spring. It does not first start after simulation testing. S5 is the controlled physical evaluation window, not the first time robots move.

## 8. Concrete five-condition implementation contracts

| Condition | Lead | Minimum completed implementation | Required diagnostic |
|---|---|---|---|
| Trajectory transfer | C | Reproduce original rigid-object evaluation separately; document cloth adaptation and shared action adapter | Per-stage failures; compare to cheap geometric/scripted sanity reference |
| Demo-conditioned ACT | D | Ordered demo tokens + current estimated observations → action chunks | Correct demo vs shuffled/no demo; performance on different rollout than conditioning demo |
| Demo-conditioned diffusion | D, E reviewer | Same demo encoder/data/action representation as ACT; alternate generative head | Sampling budget/runtime; fixed candidate count; no oracle best-of-K selection |
| Hierarchical policy | E, A perception support | Demo → typed subgoals → bounded skills; lightweight parser/model before large VLM tuning | DSL validity, order error, correct/shuffled demo, verifier on/off |
| Compact dynamics + MPC | C, B controller support | Single demo → ordered targets; estimated state+action → next state; target-conditioned bounded search and replanning | One-/multistep error versus persistence baseline; open/closed-loop and intervention counts |

Use the same final actuator interface and safety envelope. Higher-level skills and pretrained backbones introduce different priors: call this a matched downstream-condition system comparison, not proof that architecture is the only differing variable. Report pretrained models, data sources, compute, hyperparameter attempts and runtime. Reserve a particularly clean action-head comparison for ACT versus diffusion with the same encoder.

Training on development tasks is allowed. At test time prohibit parameter updates, prompt/grammar edits, fitted adapters, selection using test outcomes, additional demonstrations and human correction. Internal state estimation and numerical action planning are allowed when they do not fit policy weights. An optimizer inside MPC is not automatically forbidden; define the difference explicitly.

## 9. Experiments, metrics and leakage controls

### Task and split design

During F1, define a bounded grammar and roughly ten genuinely different short folding compositions. Target seven development and three withheld compositions; verify that differences are not only task-name changes or identical final silhouettes. All use known primitives. Freeze the new scoped protocol once approved; do not silently reuse the old shirt/hoodie split under towel names. Grammar and split membership are public protocol definitions; the sealed material is final demonstration media, test initial-state manifests, reference annotations and outcomes. A maintains storage custody and B audits accesses. Method owners must not inspect that material or hardcode plans from known held-out names; the harness passes no semantic name to policies.

Within development procedures, separate training, validation and a reserved seen-procedure test by episode/session. Workbook 2 can present this real prepared dataset. Separately seal the new-composition evaluation protocol for spring. Custody/auditing must not become a model-tuning channel. No plotting or adapting models against sealed-procedure content. External examples matching the final held-out composition must be excluded from task-specific training where identifiable; disclose unknown foundation-model pretraining rather than claiming contamination is impossible.

Proposed ZUPA-local suites, not attributed to an unverified external L0–L3 definition:

| Suite | Procedure | Shift isolated |
|---|---|---|
| L0 | Seen development compositions, reserved episodes | New execution/demonstration takes under familiar conditions |
| L1 | Seen compositions | Initial cloth pose/placement shift |
| L2 | Seen compositions | Towel size/material or appearance shift, with other factors controlled |
| L3 | Withheld compositions | New fold order/composition under the controlled core setup |

These are controlled test suites, not a claim of a universal monotonic difficulty scale. Combined shifts are a secondary experiment.

### Success and validity

Calibrate thresholds on development trajectories before final test evaluation. Reconcile code IoU 0.75 versus requirements IoU 0.70; neither becomes official by accident. Measure normalized final-shape overlap, required landmark/edge alignment, and sequence/layer correctness where the task distinguishes them. Hidden landmarks are not automatically correct; uncertain cases use the fixed validation protocol or are recorded as unscorable/failure, not silently dropped. Evaluate the scorer against positive and negative human labels; report class balance and false positives, not agreement alone.

Report success fraction, per-procedure results, confidence intervals, completion time, action count, interventions/aborts, inference latency, replans, and explicit failure categories. For physical trials use an independently scored video/camera measurement protocol where simulator truth is unavailable. Report simulated and physical results separately.

Only the harness sees semantic test procedure names and ground-truth targets. Remove informative `procedure_id`, source path, stage labels and manually assigned test DSL/goal coordinates from policy inputs. Same trial key supplies identical demo choice and initial state across methods. Normalize coordinates using a fixed algorithm, not post-hoc hand correction of each test.

### Manageable experiment budget

Pilot 10 matched cases per relevant condition on development data to profile runtime and variability; this is not the final evidence for strong generalization claims.

Proposed primary study: 5 conditions × 4 suites × 3 representative procedures per suite × 20 matched trials = 1,200 simulator episodes for a selected-checkpoint set. L0–L2 use seen procedures; L3 uses the three withheld compositions. Each trial contains exactly one demo, but demo take and initial state vary across trials. Do not multiply all procedure lists again unnoticed.

Training-seed replication is a separate budget, not the same as scene seeds. Use multiple independently trained seeds on a preregistered representative subset, expanding to all primary cases if profiling permits. Report which claims are checkpoint-conditional. Repeated trials on three procedures do not justify a claim about every possible procedure.

Start with three disturbances: grasp slip, cloth displacement and landmark occlusion. A proposed focused screen is 5 conditions × 3 disturbances × 10 matched cases = 150 additional episodes; add the other two disturbance types only after the main study is complete. Select representative perturbation tasks and schedules before testing. The main hierarchy condition includes the verifier. Reserve 60 additional verifier-off L3 trials using exactly the same three procedures × 20 trial keys, with identical maximum time/action budgets; report retry cost as well as success. This makes the proposed main-plus-perturbation-plus-innovation budget 1,410 episodes before training-seed replication and further demo-conditioning ablations. Prioritize these comparisons rather than a full Cartesian product of every setting.

Budget worker time from measured mean/p95 trial duration and GPU occupancy. For example, 1,200 episodes at 2 minutes each consume 40 serial worker-hours; at 10 minutes each, 200 hours. These are arithmetic scenarios, not measured performance. Log simulation failures separately from policy failures under a preregistered rerun rule.

## 10. Physical-transfer plan

Prefer an already supported lab robot/workcell. If considering SO-101, its official setup includes physical assembly, motor configuration and calibration [R14]; do not treat procurement as instant deployment. Verify two-gripper reachability, grasp reliability, table size, useful lift height, supported control mode and emergency-stop arrangements before selecting hardware. Do not assume the old bill of materials is correct for simultaneous bimanual teleoperation.

Proposed setup: two supported manipulators/grippers or an existing dual-arm system, one primary calibrated RGB-D view plus an additional camera only if occlusion measurements justify it, fixed table, small towels, mounting, power/USB, safe workspace, and supervised recovery procedures. Lab staff approve operating limits and the execution procedure. A+B lead; C assists control/debugging. Request specifications and actual quotes in fall, including storage, camera mounts and spare gripper materials, not only arm prices.

Gates: procurement request by November 12; availability confirmed February 5; bounded no-cloth motion and calibration before grasp trials; scripted physical single fold by March 26; frozen-policy trials only afterward. If hardware is late, keep the simulation study intact and explicitly reduce the hardware claim. A supervised teleoperation video is not autonomous one-shot success.

Use a geometric/trajectory reference and one learned method selected on development validation, not by cherry-picking final test results. Preselect one reserved seen-procedure composition and one withheld composition before final test media/outcomes are opened. Target two procedures × two methods × ten recorded attempts = 40 physical trials, subject to lab throughput and safety approval. Report the seen and withheld results separately: only the latter addresses unfamiliar-procedure acquisition, and only for that single physical composition. If only seen procedures are feasible, label the study seen-procedure sim-to-real feasibility. This is not a definitive five-method hardware ranking. Report all attempts, interventions and exclusions.

Complete all task-specific physical adaptation, controller tuning and model selection during S1–S3, before the March 26 freeze. S5 is execution and analysis, not adaptation. Routine predeclared calibration/safety checks are logged, not used to tune policies against test outcomes. Real-world development data and calibration before test freeze are allowed if disclosed. Never call such a study zero-adaptation sim-to-real. The claim is zero model update for the held-out test procedure at execution time.

## 11. Warehouse and monitored pipeline: acceptance specification

Proposed flow:

```text
Raw video / simulator episodes
  -> acquisition manifest + checksum
  -> decoding, validation, quarantine
  -> normalized observations/actions + grouped split assignment
  -> media/array store + Parquet metadata + DuckDB tables
  -> SQL quality/coverage report + model loaders + trial-results tables
```

Minimum tables: `datasets`, `episodes`, `frame_quality`, `pipeline_runs`, `model_runs`, `trials`. Store durable artifact locations, data/schema/config hashes, timestamps, split/procedure metadata, stage status, dropped counts/reasons, retries, duration and output lineage. Keep protected test metadata out of model-facing views.

Monitoring is substantive: fresh run status, throughput, invalid/missing input counts, stage duration, failed job list and recoverable restart. A CLI report or generated HTML page is sufficient for this proposed architecture; a large web application is unnecessary. Add a scheduled or on-demand reproducible command rather than building a distributed orchestrator first.

Acceptance demonstration:

1. Ingest a known development sample and show source/provenance.
2. Transform it, showing actual before/after examples and count reconciliation.
3. Query stored data with SQL; reconstruct the training manifest from the release.
4. Introduce a documented corrupt test input; observe quarantine and a failure record.
5. Rerun after correction without duplicated episodes; show recovery and updated monitoring.
6. Reproduce one model run and associated trial query from recorded versions.

This directly maps to the fall pipeline rubric. Ask the ISA to accept the proposed lab-scale warehouse/lake design before building extra infrastructure.

## 12. Dependencies and critical paths

```mermaid
flowchart LR
  K[Versioned contract] --> S[Simulator and expert]
  K --> P[Human-demo perception]
  S --> T[Paired training data]
  P --> T
  T --> M[Learned policies]
  K --> H[Harness and scorer]
  M --> R[Locked study]
  H --> R
```

```mermaid
flowchart LR
  D[Usable sample] --> C[Cleaning and schema]
  C --> W[Warehouse and monitoring]
  W --> E[EDA and evidence]
  E --> F[Fall graded demo]
```

Fall has two critical paths: the graded data pipeline and the demonstrable learned-policy path. Spring adds equipment→calibration→scripted control→development adaptation→frozen physical evaluation. DITTO reproduction, literature writing, DSL grammar and pipeline engineering can start independently; do not make every student wait for a perfect simulator or full perception model. Fixtures unblock interface tests, but never substitute for empirical results.

## 13. Risk triggers and scope decisions

| Trigger | Decision and accountable owner |
|---|---|
| No usable external sample by October 6 | A+E use an accessible permitted sample or genuinely generated simulator data, labeled accurately; no promised download counts as a result |
| No working simulator by October 12 | B+C escalate to lab/advisor, select one demonstrated compatible environment or formally revise scope; do not spend the semester building physics |
| DITTO reproduction consumes its bounded spike | C documents mismatch and preserves a clearly named cloth reference; D and the pipeline continue |
| No aligned real-human demo path by November 11 | A+D prioritize fixed-rig development recordings/alignment; explicitly label current model result sim-demo-only until that gap closes |
| No complete learned rollout by November 20 | D+C reduce M1 architecture and training task breadth; keep a real prototype and honest claim |
| Pipeline unstable on November 25 | E+A stop model stretch work and stabilize warehouse/restart/demo evidence |
| Model completion gate missed February 26 | Student owners reduce state/action/model complexity; advisor approves omissions rather than concealing them |
| Scripted physical fold not working March 26 | A+B reduce hardware to narrower supervised feasibility; simulation study proceeds unchanged |
| Final test reveals a software validity bug | Quarantine affected runs, version the fix, rerun affected conditions uniformly and disclose; no outcome-driven selective patches |
| Persistent unequal workload | Reassign a bounded integration/data task at the weekly review; model ownership does not exempt anyone from shared work |

## 14. Evidence, reporting and definition of done

Each ticket has a primary owner, reviewer, dependency, acceptance test and artifact path. Suggested board states: Planned, In progress, Review, Verified, Blocked. Percent complete is accepted work packages divided by scoped work packages, with changed denominators explained; do not invent precise progress from effort spent.

Weekly rhythm: a short planning/blocker meeting, one paired integration session, and an evidence review. Minutes identify attendance, decisions, owner/date for each issue and evidence resolving previous issues. Every student contributes one genuine number, plot, test result or reproducible artifact weekly; failed experiments count when documented honestly.

Definition of done: code reviewed, relevant tests pass, command reruns, environment/data versions recorded, actual result saved, documentation updated and a non-author reproduces the handoff. Preserve unsuccessful runs and state any checks not executed.

Deliverables by December 8: pipeline/data release, simulator and reference, ACT or accurately named simpler learned prototype, five proposals and scoped prototype evidence, proposed innovation and ablation design, full grading evidence, hardware readiness package and a realistic spring backlog.

Deliverables by the spring internal freeze: five-condition simulation results or explicitly approved reduced study, withheld-composition protocol, focused robustness and ablations, bounded physical evidence if gates pass, reproducibility archive, limitations and individual contribution record. A strong result is credible evidence and a well-controlled comparison, not a promise that every model succeeds.

## 15. Sources and traceability

Local requirements: `rubric`; implementation gaps checked in `zupa/interfaces/schema.py`, `zupa/interfaces/loaders.py`, `zupa/eval/harness.py`, `zupa/eval/metrics.py`, `scripts/smoke_test.py`, `configs/experiment.yaml`, `environment.yml`, and the existing Markdown planning documents. The local scaffolding was inspected, not replaced.

External primary sources checked October 5, 2026. These support technical facts; all schedule allocations, thresholds, counts and staffing decisions above are proposed planning judgments unless explicitly identified as rubric requirements.

- [R1] SJSU Registrar, Spring 2027 academic calendar: `https://www.sjsu.edu/registrar/calendar/spring-2027.php`.
- [R2] Mo et al., Foldsformer, arXiv:2301.03003: `https://arxiv.org/abs/2301.03003`.
- [R3] ACT / ALOHA original project: `https://tonyzhaozh.github.io/aloha/`.
- [R4] Diffusion Policy original project: `https://diffusion-policy.cs.columbia.edu/`.
- [R5] DITTO official implementation and reproduction notes: `https://github.com/robot-learning-freiburg/DITTO`.
- [R6] DITTO paper v2: `https://arxiv.org/html/2403.15203v2`.
- [R7] SoftGym official implementation/install guidance: `https://github.com/Xingyu-Lin/softgym`.
- [R8] SoftGym ClothEnv implementation: `https://raw.githubusercontent.com/Xingyu-Lin/softgym/master/softgym/envs/cloth_env.py`.
- [R9] University of Glasgow, Flat’n’Fold data record: `https://researchdata.gla.ac.uk/1881/`.
- [R10] VR-Folding official dataset card: `https://huggingface.co/datasets/robotflow/vr-folding`.
- [R11] BiFold official implementation: `https://github.com/Barbany/bifold`.
- [R12] AdaFold original project: `https://adafold.github.io/`.
- [R13] DuckDB, Reading and Writing Parquet Files: `https://duckdb.org/docs/current/data/parquet/overview`.
- [R14] LeRobot SO-101 official hardware/setup documentation: `https://huggingface.co/docs/lerobot/main/en/so101`.
