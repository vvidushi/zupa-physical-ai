# ZUPA — Full System Architecture

**Design baseline:** October 5, 2026. **Status:** proposed target architecture, grounded in the current repository and two-semester plan. This is not a claim that the illustrated system already runs.

**Audience:** students A–E, advisor, ISA and reviewers. **Core scope:** demonstration-conditioned towel manipulation, five policy conditions, simulation first, controlled physical validation second.

![ZUPA system architecture overview](../docs/assets/zupa-system-architecture.svg)

[PNG copy for slides and sharing](../docs/assets/zupa-system-architecture.png)

**How to read this document:** start with the overview and worked example; use the component/interface tables to implement it; use the deployment, data-access and failure sections to keep it correct. Mermaid blocks provide editable detailed diagrams. The SVG above is a standalone, scalable overview suitable for presentations.

Companions: `ZUPA_Two_Semester_Plan_Tabular.md` for ownership/dates; `ZUPA_Project_Prerequisites_and_Step_by_Step_Guide.md` for setup; `ZUPA_Two_Semester_Plan_2026-10-05.md` for research scope and evaluation budgets.

## 1. Architecture in one sentence

**Offline, build validated datasets and train policies; at execution, give one frozen policy one human demonstration and current observations, execute its bounded actions in simulation or on approved hardware, and score the resulting trace through a separate evaluator.**

There are two distinct outputs: an operational data/robot-learning platform and research evidence comparing the policy representations. A working pipeline is not proof of generalization; a good-looking fold is not a complete evaluation.

### 1.1 System boundaries

| Inside the project | External dependency / input | Deliberately outside the initial scope |
|---|---|---|
| Source adapters, validation, release manifests, warehouse, monitoring | Approved public datasets and participant recordings | Building a distributed enterprise data platform |
| Perception/alignment, demo conditioning, five policy adapters | Selected pretrained models and upstream implementations | Training a large foundation model from scratch |
| Trial runner, constraints, simulator bridge, metrics and analysis | Linux lab GPU, compatible simulator/container runtime | Implementing a new cloth physics engine |
| Physical adapter and experiment records | Supported lab workcell and operating approval | Production deployment or unsupervised robot operation |

### 1.2 Non-negotiable design rules

1. Exactly one test demonstration; no test-time fitting of weights, adapters, grammar, prompts or thresholds.
2. Exactly one policy condition per trial. The five policies are alternatives, not an ensemble voting on each action.
3. Identical allowed sensor information, action envelope and matched trial definitions across methods; disclose different pretrained models and skill priors.
4. Training/development data and sealed final-test artifacts have separate access paths.
5. The evaluator’s target, semantic procedure ID and perturbation schedule never enter policy inputs.
6. The physics engine and modern ML stack communicate through a versioned interface, not incompatible Python imports.
7. Every command, observation, intervention, failure and terminal state is traceable to versioned artifacts.
8. Hardware safeguards operate independently of the learned policy. Python code is not claimed to be a certified or hard-real-time safety controller.

## 2. What Exists Today

| Component | Inspected location | Actual current status | Target change |
|---|---|---|---|
| Data types | `zupa/interfaces/schema.py` | Dataclasses exist; one-tool Action; Demo reuses full Obs | Versioned two-tool, modality-aware and sanitized interfaces |
| Split enforcement | `zupa/interfaces/loaders.py` | Training/validation guard exists; actual loaders raise NotImplementedError | Real loaders, grouped splits, release validation and complete access checks |
| Policy interface | `zupa/models/base.py` | Abstract reset/act contract | Explicit frozen package, runtime state, diagnostics and feedback |
| Five policies | `zupa/models/*/policy.py` | Files/classes exist, but reset/act are stubs | Implement the five conditions; do not call their presence completed models |
| Trial loop | `zupa/eval/harness.py` | Basic reset/act/step and final metrics | Complete persisted trace, budgets, freeze verification, failure states and isolation |
| Metrics | `zupa/eval/metrics.py` | IoU/visible-landmark functions | Calibrated scoring with visibility, sequence/layer validity and explicit uncertainty |
| Simulator/perception/skills | `zupa/envs/`, `zupa/perception/`, `zupa/skills/` | Package scaffolding | Working adapters and components |
| Ingestion and smoke test | `scripts/ingest_*.py`, `scripts/smoke_test.py` | Ingestion stubs; smoke deliberately reports blockers | Genuine data and execution integration tests |
| Warehouse, registry and robot integration | Proposed below | Not implemented as described | Add incrementally, not as a large prerequisite platform |

No source code was changed to create this architecture.

## 3. End-to-End Context

```mermaid
flowchart LR
    DEV["Development data and expert rollouts"] --> OFF["Offline pipeline and training"]
    OFF --> BUNDLE["Approved frozen model bundle"]
    DEMO["One test demonstration"] --> RUN["Matched trial execution"]
    BUNDLE --> RUN
    RUN --> WORLD["One backend: simulator or hardware"]
    WORLD -->|"new sensor observations"| RUN
    RUN --> TRACE["Immutable execution trace"]
    TRACE --> EVAL["Private scoring and comparison"]
    PRIVATE["Private references and trial manifest"] --> EVAL
```

The private runner also uses the trial manifest to initialize the environment. Those setup fields are not passed through to the policy. Evaluation produces reports, not a hidden feedback channel that tunes policies during final testing.

### 3.1 Three operating modes

| Mode | Allowed data | May learned parameters change? | Output |
|---|---|---|---|
| Development/training | Approved development train split; validation only for declared selection | Yes, within the documented training procedure | Dataset/model releases and validation evidence |
| Frozen simulation evaluation | One selected demo, allowed observations, matched simulated scene | No | Scored simulation trial and complete trace |
| Frozen physical evaluation | One selected demo, measured sensor/tool state, approved workcell | No; development adaptation must already be finished | Separately reported physical evidence and interventions |

Fixtures, oracle-expert generation and rigid-object DITTO reproduction are diagnostic workflows with explicit labels; they are not silently mixed into the final learned-policy results.

## 4. Component Architecture and Ownership

| ID / component | What it does | Input → output | Primary / partner | Build boundary |
|---|---|---|---|---|
| C01 Acquisition adapters | Inspect and acquire a specific source with provenance | Source files → raw artifacts and source manifest | A / E | Independent of simulator readiness for existing data |
| C02 Data validation/transform | Decode, align, normalize units, quarantine invalid input | Raw artifacts → validated episodes and quality records | A / E | Fixed, versioned transforms |
| C03 Dataset release builder | Group splits, enforce eligibility and publish immutable releases | Validated episodes → train/val/test indices and paired examples | A / B | Train-only fitted preprocessing |
| C04 Artifact store/catalog | Store media/arrays and expose queryable metadata | Releases/run shards → Parquet snapshots and DuckDB catalog | E / A | One aggregation writer; snapshots for readers |
| C05 Shared perception/alignment | Interpret actual demo/live sensors consistently | Images, available depth and calibration → estimated mask/landmarks/features | A / B | No hidden simulator truth in normal policy inputs |
| C06 Training/export adapters | Prepare policy-specific batches without changing the common semantics | Development release → training batches | D / E | Same declared downstream data; provenance retained |
| C07 Training jobs | Fit method parameters and select on development validation | Batches/config → candidate checkpoints | C/D/E / B audits | No access to sealed final-test content |
| C08 Model bundle registry | Package and approve complete reproducible inference state | Checkpoint + code/config → immutable bundle | D / E | A directory/manifest initially, not a new server |
| C09 Trial runner | Select case and method; manage lifecycle and budgets | Private TrialSpec + bundle → controlled trial | B / C | Privileged supervisor, not the policy itself |
| C10 Frozen policy worker | Convert the single demo and allowed observations to actions | PolicyDemo + PolicyObs → ActionProposal or Done | C/D/E / B | Exactly one selected policy; disposable per-trial state |
| C11 Action validation/governor | Reject invalid/stale/unreachable requests and apply declared bounds | ActionProposal → accepted command or abort | B / C | Shared rules; no procedure-specific hidden planner |
| C12 Backend adapters | Translate common commands and return measured observations | Accepted action → sensor packet + execution receipt | B / C for sim; A for hardware | Simulator and robot implementations share semantics, not native commands |
| C13 Trace recorder | Save complete events and numerical/media artifacts | Observations, actions and events → immutable trace shards | B / E | Independent of success/failure outcome |
| C14 Private scorer/analysis | Score with fixed references and compare matched results | Trace + private references → metrics, uncertainty, reports | B / A | No evaluator targets passed to C10 |

## 5. Offline Data and Training Architecture

```mermaid
flowchart LR
    RAW["Raw media and simulated episodes"] --> ING["Source adapters and checksums"]
    ING --> QA["Validation and transformations"]
    QA -->|"invalid"| BAD["Quarantine plus reason"]
    QA --> REL["Versioned release builder"]
    REL --> DEV["Development train and validation releases"]
    REL --> SEALED["Sealed final-test storage"]
    DEV --> PAIRS["Demo and rollout pair sets"]
    PAIRS --> TRAIN["Policy training jobs"]
    TRAIN --> VAL["Development-only selection"]
    VAL --> REG["Approved frozen bundle"]
```

### 5.1 Source adapters are not interchangeable

Keep source identity, actual modalities, calibration quality and action meaning. A human recording provides a demonstration; it does not automatically provide robot joint-action labels. A simulated expert provides controllable action supervision, but it is not real-human evidence. A loader must explicitly declare what each source can support.

The first implementation handles one usable source plus generated simulator episodes. Additional sources are adapters, not prerequisites for the entire system.

### 5.2 Paired supervision

A training pair is `(demo from development take X, rollout from another take Y of the same procedure)`. Its manifest contains release, demo and rollout references and the allowed split. Avoid training exclusively on an episode conditioning on itself. For action chunks, stop at episode boundaries and mask padding.

The loader exposes images/features and action targets. Procedure IDs remain in indexing/auditing metadata, not as a shortcut feature. Normalization statistics are fitted only on training data. Learned perception checkpoints and prompt policies are versioned with the release/model bundle.

### 5.3 Data planes and access

| Area | Contents | Writers | Readers |
|---|---|---|---|
| Raw store | Original permitted source bytes | Acquisition jobs | Approved validation jobs |
| Development release | Validated media/arrays, splits, train/val pair sets | Release builder | Approved training and development tools |
| Sealed test store | Final demos, scenes, references and labels | Controlled preparation/custodian | Privileged runner/scorer; no unrestricted model-worker mount |
| Sanitized trial view | Only the current demo and sensor inputs | Runner/frontend | Current policy worker |
| Trace/run shards | Events, actions, observations, outcomes | Independent trial/training workers | Aggregator and authorized analysis |
| Published snapshots | Queryable approved metadata/results | One aggregator | Student notebooks and report generation |

## 6. Storage and Lineage Architecture

Large RGB/depth/array artifacts remain files; the catalog contains identifiers, relative locations, versions and checksums. Use immutable release manifests as the source of truth, not a live mutable query that changes a training dataset mid-run.

```mermaid
erDiagram
    DATASET_RELEASE ||--o{ PAIR_SET : provides
    PAIR_SET ||--o{ TRAINING_RUN : feeds
    TRAINING_RUN ||--o{ MODEL_BUNDLE : produces
    MODEL_BUNDLE ||--o{ TRIAL : executes
    TRIAL_SPEC ||--o{ TRIAL : matches
    TRIAL ||--o{ TRACE_ARTIFACT : records
    TRIAL ||--o| METRIC_RECORD : scores
```

A baseline using pretrained components can register a provenance/import run instead of pretending it was trained on local data. Incomplete/invalid trials can lack a valid metric record but must retain their status and trace.

| Entity | Minimum keys / fields |
|---|---|
| DatasetRelease | `release_id`, schema version, artifact hashes, split policy, transform/perception versions |
| PairSet | `pair_set_id`, release ID, demo/rollout members, eligibility and normalization reference |
| TrainingRun | `training_run_id`, pair set, code/config, training seed, external/pretrained sources, runtime |
| ModelBundle | `bundle_id`, checkpoint hash, frozen component versions, expected schema/action space, runtime/build lock |
| TrialSpec — private | `trial_spec_id`, scene state, procedure/suite, demo reference, disturbance schedule, reference labels, common limits |
| Trial | `trial_id`, trial-spec ID, bundle ID, inference seed, backend/version, status, termination reason |
| TraceArtifact | `artifact_id`, trial ID, step/event range, checksum, path, committed state |
| MetricRecord | Trial ID, scorer/config version, success/uncertainty, timing/action/intervention metrics |
| PipelineRun | Stage, input/config hashes, start/end, counts, status/error and retry linkage |

**Concurrency decision:** separate jobs write independent shards. A controlled aggregator publishes catalog transactions and immutable snapshots. Ordinary in-process DuckDB uses one read/write process or multiple read-only processes without a writer, so five workers must not all write a shared native database file. This design does not require a distributed database service. [R1]

Commit output files first, then publish the manifest. Readers see only committed snapshots. A partial or corrupt output is not a completed release. Cache keys include input content and transform/model version; caching must not silently reuse preprocessing from a different configuration.

## 7. Frozen Inference Architecture

```mermaid
flowchart LR
    DEMO["One human demo"] --> PRE["Frozen perception and alignment"]
    SENSOR["Current measured sensors"] --> PRE
    PRE --> INPUT["Sanitized policy inputs"]
    INPUT --> POLICY["One selected frozen policy"]
    POLICY --> GOV["Action validator and governor"]
    GOV --> ENV["Selected execution backend"]
    ENV -->|"next raw observation"| SENSOR
    POLICY -.-> TRACE["Complete trace recorder"]
    GOV -.-> TRACE
    ENV -.-> TRACE
```

### 7.1 Shared frontend, not an artificial single embedding

`PolicyDemo` retains allowed ordered visual evidence, available depth/calibration and estimated masks/landmarks. `PolicyObs` contains current deployable observations and measured tool state. The frontend uses the same declared algorithms/configuration across conditions.

Policy-specific representations are then allowed: DITTO may require correspondences; hierarchy produces semantic subgoals; MPC produces ordered state targets. Only ACT and diffusion are required to share the same demo encoder for their controlled action-head comparison. Do not remove information needed by the baseline merely to force all methods through an unsuitable vector.

Human-camera and robot-camera coordinates are aligned through an explicit calibrated/normalized frame mapping. Missing depth stays marked missing. A planar mapping is not silently treated as full reconstruction of lifted cloth motion.

### 7.2 Five policy internals

| Condition / owner | Demonstration branch | Current-observation branch | Action production | Runtime state allowed |
|---|---|---|---|---|
| Trajectory reference / C | Correspondences and demo motion representation | Registration/alignment against observed cloth | Adapted trajectory through the common action adapter | Registration estimates and trajectory progress |
| ACT / D | Ordered frozen demo encoder → conditioning tokens | Visual/tool-state features | Demo-conditioned chunk decoder → queued bounded actions | Action queue and transient inference state |
| Diffusion / D | Same encoder as ACT | Same declared inputs/data semantics | Denoising action sampler → selected action chunk | Sampler/action queue; fixed sampling rule |
| Hierarchy / E | Video-to-typed-subgoal parser | Estimated state and confidence | Skill executor plus optional progress verifier | Subgoal index, bounded retry state |
| Dynamics + MPC / C | Ordered target-state extractor | Estimated cloth/tool state | Learned rollout prediction + bounded candidate search | State estimate, target progress, candidate plans |

ACT’s original formulation predicts chunks from observations; the unfamiliar human-demo interface here is a ZUPA extension, not a feature established merely by installing the upstream policy. [R4]

```mermaid
flowchart LR
    DEMO["Ordered demo evidence"] --> ENC["Shared demo encoder"]
    OBS["Current observation"] --> ACT["ACT action decoder"]
    OBS --> DIFF["Diffusion action sampler"]
    ENC --> ACT
    ENC --> DIFF
    ACT --> CHUNK["Action chunks under common limits"]
    DIFF --> CHUNK
```

```mermaid
flowchart LR
    DEMO["One demo"] --> PARSER["Typed subgoal parser"]
    PARSER --> EXEC["Skill executor"]
    OBS["Current estimated observation"] --> VERIFY["Confidence and progress verifier"]
    EXEC --> ACTION["Common action proposal"]
    VERIFY -->|"continue or bounded retry"| EXEC
```

```mermaid
flowchart LR
    DEMO["One demo"] --> TARGET["Ordered inferred targets"]
    OBS["Estimated cloth and tool state"] --> PLAN["Bounded MPC candidate search"]
    TARGET --> PLAN
    DYN["Frozen learned dynamics"] --> PLAN
    PLAN --> ACTION["Execute one part and reobserve"]
```

The hierarchy’s verifier-off comparison keeps the parser, skill executor and maximum action/time budget unchanged. MPC must not read the evaluator’s FoldTemplate, target annotations or a manually authored test plan.

### 7.3 No hidden ensemble

The runner selects one condition and its approved bundle before reset. It does not run all methods and choose whichever action later scores best. Candidate sampling within a method uses only permitted observations and its fixed inference-time objective.

## 8. Proposed Interface Contracts

These names and signatures are implementation targets. They are not currently working APIs.

| Contract | Required data | Must not contain |
|---|---|---|
| PolicyDemoV2 | Ordered frames; timestamps; actual available modalities; calibration/frame mapping; estimated masks/landmarks and validity | Semantic procedure name; source filename giving the answer; reference DSL; evaluator target |
| PolicyObsV2 | Observation sequence ID; RGB/depth with validity; calibration; estimated cloth state; two measured tool positions/gripper states; freshness | Particle ground truth, future observations or scheduled disturbance labels |
| ActionProposalV2 | Proposed two-tool translations `(2,3)`; grasp states `(2,)`; based-on observation ID; validity horizon; optional declared completion | Direct arbitrary motor commands from the learned policy |
| ExecutionReceipt | Request ID; accepted/rejected/unknown; bounded command sent; reason; measured feedback in the next observation | An unsupported claim that command acceptance proves physical success |
| StepResult | Next raw sensor packet; receipt; timestamp; backend status | Fold score as a hidden control signal |
| PolicyDiagnostics | Replans, retries, chunk refresh and inference timing | Evaluator truth fed back into the policy |
| TrialSpec — private | Scene/demo selection, reference labels, suite, seed, perturbation and common budgets | Nothing from this object is passed wholesale into a policy |

### 8.1 Coordinate and timing rules

- Fix left/right tool identity, table axes, metres/radians, transform direction and mask-camera association.
- Initially constrain tool orientation; the physical adapter handles supported joint-space execution and reachability.
- Action chunks remain internal to their policy wrapper. It emits one current proposal at each executor tick.
- Record chunk horizon and execution prefix separately. Receiving fresh observations does not mean every method uses them equally; that is a disclosed method characteristic.
- Record camera capture time, observation time, decision duration, command time and measured return time. Do not equate camera FPS, policy rate and servo rate.
- Freshness/time limits are measured and fixed before evaluation, not chosen as unverified universal millisecond claims.
- Changing from the old one-tool Action to V2 invalidates incompatible data/checkpoints. Migrate explicitly or reject; do not fill a nonexistent second arm with hidden defaults.

### 8.2 Logical API

```python
# Proposed signatures only; implementations do not yet exist.
class FrozenPolicy:
    def reset(self, demo: PolicyDemoV2, options: PublicRunOptions): ...
    def propose(self, obs: PolicyObsV2, feedback: ExecutionReceipt | None): ...
    def diagnostics(self): ...

class ExecutionBackend:
    def prepare(self, scene_spec: PrivateSceneSpec): ...
    def step(self, action: AcceptedAction): ...
    def safe_stop(self, reason: str): ...
    def close(self): ...
```

Public options contain the fixed control/compute envelope and inference RNG configuration, not the test procedure, suite label, hidden target or disturbance schedule. Perception and any learned target/parser modules belong in the frozen bundle, even when implemented as separate processes.

## 9. One Trial, Message by Message

```mermaid
sequenceDiagram
    participant R as Privileged runner
    participant P as Frozen policy worker
    participant X as Execution backend
    participant L as Recorder and scorer
    R->>X: Prepare private matched scene
    X-->>R: Initial raw observation
    R->>P: Reset with sanitized single demo and allowed options
    R->>L: Record manifest, versions, initial state and frozen hashes
    loop Until completion, budget limit or abort
        R->>P: Estimated observation and execution feedback
        P-->>R: Action proposal or declared done
        R->>R: Validate freshness, bounds and remaining budget
        R->>X: Apply accepted action once
        X-->>R: Receipt and next raw observation
        R->>L: Append raw/estimated observations and action trace
    end
    R->>X: Approved stop and close procedure
    R->>L: Terminal observation, termination reason and post-run hashes
    L->>L: Score using private fixed references
```

The loop diagram shows the accepted-action path. Invalid proposals, stale inputs, backend faults and completion follow the explicit lifecycle below rather than sending an action. If the policy declares done, the independent scorer still determines success.

Measure environment preparation, demo conditioning and control-loop time separately. The existing harness starts its timer after `policy.reset`; the architecture must not hide expensive demo processing when reporting end-to-end latency.

## 10. Execution Lifecycle and Fault Handling

| State | Entry / work | Exit condition |
|---|---|---|
| PREPARED | Validate bundle/schema, create output directory, verify eligibility and initialize private scene | Valid initial observation and writable trace |
| CONDITIONED | Process the single sanitized demo; initialize disposable runtime state; verify frozen components | Ready to propose |
| RUNNING | Observe → propose → validate → execute → record | Policy done, timeout, budget exhausted, safety/backend fault |
| TERMINATED | Approved stopping procedure; persist terminal observation and reason | Outputs complete or explicitly partial |
| SCORED | Apply fixed private scorer when inputs are valid | Metric record or explicit unscorable status |
| COMMITTED | Publish trace manifest/checksums and aggregate metadata | Available for analysis; no silent rewriting |

Terminal outcomes distinguish `policy_done`, `step_limit`, `wall_time_limit`, `invalid_action`, `stale_observation`, `safety_abort`, `backend_fault` and `user_stop`. A termination reason is separate from task success.

| Failure | Required behavior | Record |
|---|---|---|
| Missing/invalid input | Reject or use the predeclared modality policy; never fabricate valid measurements | Input ID, validation reason |
| Stale observation/action | Do not execute against an obsolete state | Sequence IDs, timestamps, limit |
| Small action-bound adjustment | Apply only a declared deterministic rule shared by methods | Original proposal, applied command, clipping amount |
| Nonfinite/unreachable/unsafe proposal | Reject and trigger the approved stop/abort path | Reason, state and action |
| Uncertain command acknowledgement | Do not blindly resend movement; reconcile if supported or stop with unknown execution state | Request ID and last confirmed observation |
| Worker crash | Preserve partial traces; record infrastructure failure under the fixed rerun policy | Last event/receipt, logs and version |
| Physical intervention | Record immediately; do not count it as unassisted success | Operator event, reason and recovery |

There is at most one in-flight action per environment instance. Sequence IDs/deduplication prevent duplicate application within a supported live session; they do not magically guarantee exactly-once physical execution across crashes. Data-processing retries may be automatic; physical command retries are not.

## 11. Frozen-State and Evaluation Separation

| Artifact / information | Development training | Policy during final inference | Runner / scorer |
|---|---|---|---|
| Development examples | Yes, according to split | Only what is encoded in the approved bundle or declared fixed priors | Provenance/audit access |
| Current single test demo | No fitting on it | Yes, sanitized once per trial | Yes |
| Current sensor/tool state | Training according to release | Yes | Yes |
| Test procedure name and reference plan | Not task-specific training input | No | Yes, where necessary for setup/scoring |
| Final target and simulator particle truth | Labeled expert/training/diagnostic use only | No in main comparison | Yes for declared evaluation |
| Perturbation schedule | Development experiments only | No; its observed effects are visible | Yes |
| Final scores from other test trials | No tuning | No cross-trial feedback channel | Analysis only |

Hash frozen model parameters, persistent learned buffers, perception/parser/target-extractor versions, normalizers and configuration before/after a run. Put action queues, recurrent episode state, inferred plan progress and MPC candidates in separate disposable runtime state. Planning changes are allowed; fitting model weights is not.

The current split guard is helpful but not sufficient. In the target deployment, model workers receive a restricted read-only bundle and sanitized trial input, without a mount of the whole sealed dataset or private scorer. Typed interfaces reduce accidental leakage; they are not by themselves a formal security sandbox.

## 12. Deployment Architecture

```mermaid
flowchart LR
    LAPTOP["Student laptops: code, EDA, reports"] --> STORE["Approved shared artifacts and snapshots"]
    STORE --> GPU["Modern training or policy worker"]
    RUN["Trial supervisor and recorder"] --> GPU
    RUN <--> SIM["Isolated legacy simulator worker"]
    RUN <--> ROBOT["Approved local robot controller"]
    RUN --> STORE
```

One backend is active per trial. Bulk experiment parallelism means additional isolated workers with sufficient GPU/CPU capacity, not multiple controllers commanding the same physical robot.

| Runtime | Proposed responsibility | Compatibility / privilege boundary |
|---|---|---|
| `zupa-core` | Current tests, EDA, validation, aggregation/reporting | Establish current Python 3.10 baseline; migrate only through tested changes |
| `zupa-policy` | Modern policy training and frozen inference | Selected LeRobot v0.6.1 requires Python 3.12+; resolve a compatible pinned ML stack [R2] |
| Simulator worker | Physics, rendering and state stepping | Keep SoftGym’s legacy environment separate; its documented setup differs substantially from modern policy dependencies [R3] |
| Robot control workstation/process | Hardware API, measured state, low-level approved limits/stop | Lab-approved software and operating procedure; not a cloud dependency |
| Catalog aggregator | Publish committed metadata/snapshots | One native-database writer; workers exchange files/manifests [R1] |

Start with framed local messages plus numeric array payloads or shared-file descriptors, a schema handshake and explicit size limits. Use JSON for control metadata and reviewed non-executable array formats. Do not deserialize arbitrary pickle from external data. A localhost/approved-host connection is enough; Kafka, Kubernetes and a public API are not prerequisites.

The compatibility handshake verifies schema version, action-space ID, camera/calibration convention, control interval and model expectations before any action. A mismatch aborts before motion or data collection.

## 13. Physical Adapter and Simulation-to-Real Boundary

The common interface does not make simulation and hardware equivalent. The adapter must translate tool requests into supported native controls, check reachability, expose measured feedback and implement the lab-approved stop behavior. Two simulated attached particles are not the same thing as two reliable physical grasps.

| Concern | Simulation implementation | Physical implementation |
|---|---|---|
| Reset | Controlled scene seed/snapshot | Documented placement procedure and measured starting state |
| Action | Two-tool physics step | Approved native controller/joint command path |
| Observation | Rendered sensors, with privileged truth kept separate | Actual RGB/depth/tool/gripper measurements and freshness |
| Calibration | Known simulation transforms | Measured camera/table/robot transforms and versioned checks |
| Disturbance | Runner-controlled injection | Only separately approved, supervised procedures |
| Timing | Defined simulator step; possible faster-than-real-time execution | Measured sensor/policy/controller rates and latency |
| Stop/fault | Stop stepping and persist failure | Approved physical stop/isolation procedure and operator intervention |
| Matching | Reuse exact stored simulated initial state | Approximate blocked/paired setup with measured variation and recorded order |

Physical trials require approved commissioning, bounded no-cloth motion, calibration and scripted folding before learned-policy execution. Development adaptation is finished before the physical test freeze. The physical study uses a selected reference and learned method; it does not automatically reproduce the full simulation matrix. Physical and simulated statistics remain separate.

## 14. Scoring, Analysis and Reporting

The private scorer combines the declared final-shape/landmark checks with any required sequence/layer criteria. Calibrate on development positives and negatives; reconcile inconsistent old thresholds before test freeze. Unknown/invisible landmarks do not automatically count as correct. Record unscorable cases rather than silently excluding them.

| Output | Contents | Consumer |
|---|---|---|
| Per-trial result | Success/uncertainty, termination, IoU/alignment where meaningful, timing, actions, retries, interventions | Audited result tables |
| Per-procedure report | Denominators, failure breakdown, paired method outcomes | Research comparison |
| Runtime/compute report | Demo preprocessing, planning, actuation-loop and total time; training/inference budgets | Feasibility and fairness analysis |
| Ablation report | Same hierarchy with/without verifier; correct/shuffled/no demo; declared planner comparisons | Contribution assessment |
| Data-pipeline report | Stage counts, lineage, corruption, duration, retries and release coverage | Rubric evidence and debugging |
| Physical report | Seen and withheld procedure outcomes, interventions, calibration limits and transfer changes | Limited real-world validation |

The main plan proposes 1,200 primary simulation episodes plus focused perturbations and 60 matched verifier-off trials. The architecture implements the manifest and trace controls; it does not promise that every experimental cell or training-seed replication is affordable. Profile before scheduling, and state any reduced study explicitly.

## 15. Proposed Repository Boundaries

The following combines real directories with explicitly proposed additions. Existing policy files remain stubs until implemented.

```text
zupa/
  interfaces/         # existing: schema, version checks and sanitized public types
  data/               # proposed: validation, releases, pair sets, normalization
  perception/         # scaffold: demo/live estimators and coordinate alignment
  models/
    base.py           # existing abstract policy; extend frozen/runtime separation
    ditto/            # existing stub: documented trajectory-transfer adaptation
    m1_act/           # existing stub: demo-conditioned ACT
    m2_diffusion/     # existing stub: shared encoder, different action head
    m3_hier/          # existing stub: parser, progress verifier, skill adapter
    m4_wm/            # existing stub: target extraction, dynamics and MPC
  skills/             # scaffold: declared bounded primitives
  control/            # proposed: action validation, timing and execution receipts
  envs/               # scaffold: simulator and physical backend adapters
  runtime/            # proposed: worker protocol, lifecycle and tracing
  eval/               # existing basics: extend private scoring, suites and stats
  catalog/            # proposed: aggregation, lineage and snapshot publishing
scripts/              # existing ingest/smoke stubs; add tested entry points
configs/              # versioned schemas, releases, suites, model/control configs
workers/softgym/       # proposed isolated legacy worker, not imported by ML process
notebooks/            # proposed development EDA, not hidden final-test tuning
```

Do not turn each directory into a separately deployed microservice. These are ownership/test boundaries in a small research codebase; only incompatible or privileged runtimes need process isolation.

## 16. Student Ownership and Handoffs

| Student | Owns | Receives | Delivers | Most important review |
|---|---|---|---|---|
| A | Acquisition, data quality, perception/alignment, test-media custody | Raw sources, camera calibration support, simulator exports | Validated releases, estimated observations, annotation evidence | Coordinate/modalities and leakage |
| B | Contracts, simulator/robot adapters, runner, governor, private evaluation | Model bundles, input releases, lab constraints | Stable execution API, matched traces, scoring/results | Reproducibility, action safety and no hidden truth |
| C | DITTO adaptation, dynamics/MPC, simulator/control support | Demo evidence, development transitions, executor API | Reference and MPC bundles with target extraction and diagnostics | Goal provenance and control feasibility |
| D | Shared demo encoder, ACT/diffusion, training conventions | Paired data and common action/observation contract | Frozen action-policy bundles and conditioning ablations | Demo dependence and matched action-head comparison |
| E | Warehouse/monitoring, hierarchy/parser/verifier, release support | Validated artifacts, demo evidence and skill contract | Queryable snapshots, hierarchy bundle, verifier ablation | Idempotence, plan provenance and retry accounting |

B defines evaluation and audits it; C/D/E execute their assigned model runs. Nobody becomes a full-time operator or documentation-only student. Each handoff includes versioned data/config, a runnable example, positive/negative tests and a non-author reproduction.

## 17. Architecture Decisions and Delivery Stages

| Decision | Chosen approach | Reason / trade-off |
|---|---|---|
| D01 Core task | Towel-first, two grasp points, known primitives/new compositions | Reduces physics/perception breadth while preserving the scoped research question |
| D02 Policy comparison | Five alternatives, one per trial | Prevents a hidden ensemble or oracle method selection |
| D03 Shared information | Common sanitized sensor/demo evidence; method-specific representations | Comparable input access without forcing an unsuitable universal embedding |
| D04 ACT/diffusion comparison | Same demo encoder and downstream data | A narrower controlled comparison within the broader systems study |
| D05 Data persistence | Immutable artifacts and manifests, Parquet, single-writer catalog | Reproducibility with modest infrastructure |
| D06 Runtime split | Modern policy process and isolated simulator worker | Dependency compatibility and controlled interfaces |
| D07 Evaluation boundary | Private runner/scorer, restricted policy input | Prevents target, procedure and disturbance leakage |
| D08 Action boundary | Shared validation plus backend-specific approved execution | Avoids sending unconstrained model output directly to hardware |
| D09 Physical scope | Selected-method/reference feasibility study | Keeps a second semester hardware integration from consuming the entire comparison |
| D10 Scope control | No public web app, giant model or new simulator engine initially | Spend effort on the graded pipeline and defensible experiments |

| Stage | Architecture that must work | Acceptance evidence |
|---|---|---|
| Fall foundation | Acquisition → release/catalog; scripted sim → complete trace | Idempotent pipeline, queryable data, replayable fold |
| Fall prototype | Demo frontend → ACT/reference → same executor/scorer | Measured rollouts, wrong-demo test, validated scorer and report artifacts |
| Spring integration | All five bundles, isolated runtimes, shared constraints | Development pilots, complete contracts and freeze audit |
| Spring final study | Sealed manifest → frozen execution → private scoring → paired analysis | Complete results, failures, provenance and declared uncertainty |
| Physical validation | Approved robot adapter with measured sensors and bounded control | Commissioning record, frozen tests and separate physical report |

## 18. Architecture Acceptance Checklist

- [ ] Every policy accepts one sanitized demo and actual allowed observations.
- [ ] The five conditions are selected before execution; no ensemble/oracle selection exists.
- [ ] All fitted components, normalizers, prompts/grammar and configuration are versioned/frozen.
- [ ] Two-tool coordinates, modality flags, timing and action units are tested end to end.
- [ ] No model worker reads the complete sealed store, evaluator targets or semantic test IDs.
- [ ] MPC goals are extracted from the demonstration; hierarchy plans are not supplied by an evaluator.
- [ ] Requested, constrained, sent and measured actions are distinguishable in the trace.
- [ ] Timeout/unknown acknowledgement does not cause blind physical movement retries.
- [ ] Policy completion and independently measured task success are separate.
- [ ] Raw terminal observations, diagnostics, failures and interventions are persisted.
- [ ] Concurrent workers do not corrupt a shared catalog or mutate an existing release.
- [ ] A non-author can reproduce a short trial from bundle, scene and trace manifests.
- [ ] Physical matching limitations and any development adaptation are disclosed.
- [ ] A diagram box marked as proposed has a corresponding implementation/test work item.

## 19. Evidence and Sources

Architecture choices are proposed project decisions. As-is findings come from the inspected local code. External sources support compatibility and reuse facts, not claims that this architecture has been implemented or benchmarked.

| Ref | Source / reason | Address |
|---|---|---|
| R1 | DuckDB native concurrency: supports the single-writer/snapshot decision | `https://duckdb.org/docs/current/connect/concurrency` |
| R2 | LeRobot v0.6.1 package metadata: runtime/dependency requirements | `https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/pyproject.toml` |
| R3 | SoftGym official repository: environment and legacy installation context | `https://github.com/Xingyu-Lin/softgym` |
| R4 | ACT original project: chunk-based action prediction; ZUPA adds demo conditioning | `https://tonyzhaozh.github.io/aloha/` |

Local files: `zupa/interfaces/schema.py`, `zupa/interfaces/loaders.py`, `zupa/models/base.py`, all five `zupa/models/*/policy.py` stubs, `zupa/eval/harness.py`, `zupa/eval/metrics.py`, `configs/experiment.yaml`, `tests/`, `scripts/smoke_test.py`, `rubric` and the existing planning/setup documents. Refer to the beginner guide’s source table for the wider primary literature and hardware references.
