# ZUPA: Project Prerequisites and Step-by-Step Beginner Guide

**Research checked:** October 5, 2026. **Audience:** five MSc data science students with little robotics experience. **Purpose:** explain what to obtain, learn, install, implement, measure and demonstrate—not merely when to do it.

Companion documents:
- `ZUPA_Two_Semester_Plan_Tabular.md`: individual A–E responsibilities and dates.
- `ZUPA_Two_Semester_Plan_2026-10-05.md`: full research plan, scope decisions and experimental design.
- Project-root `rubric`: official fall assessment requirements.

**Important:** this document was researched and written; its installation commands were not executed on your lab machines. Nothing here means a model, simulator or robot is already working. A working local installation depends on the actual GPU, driver, operating system and access permissions.

## How to use this guide

1. Read sections 1–6 together before buying hardware or starting model training.
2. Complete steps 1–5 to establish a reliable development environment.
3. Build one small end-to-end path through steps 6–12 before scaling data or adding model families.
4. Complete the remaining methods and controlled evaluation in steps 13–16.
5. Move to physical robots only after the commissioning gates in step 17.

**Command labels:** **RUN AFTER SETUP** means an existing command or upstream example; **TO BUILD** means your team must implement the feature first; **EXAMPLE** means a proposed interface or data shape, not an existing artifact. Commands containing paths must be adapted to the machine on which they run. Do not copy every command into one terminal session: the environments are intentionally separate.

## 1. What are we actually trying to build?

Imagine showing a robot one video of a person folding a towel. The robot then sees a towel on its own table and must execute that folding procedure. It may have trained on other folds beforehand, but it cannot fine-tune itself on the test demonstration.

You are building a research system with six parts:

| Part | Plain-English job | Example output |
|---|---|---|
| Data pipeline | Collect, clean, organize and validate examples | A versioned dataset and quality report |
| Perception | Turn camera images into useful observations | Towel mask, corners, visibility and confidence |
| Simulator | Provide a repeatable virtual towel and grasping tools | Images and state changes after an action |
| Policy | Decide the next action from the demo and current observation | Two tool movements and grasp/release commands |
| Evaluation | Decide what happened using a fixed protocol | Success, failure category, time and action count |
| Physical adapter | Execute allowed actions on real equipment | Bounded, monitored motion with recorded feedback |

The research compares five conditions: trajectory transfer, demo-conditioned ACT, demo-conditioned diffusion, a hierarchical policy, and learned dynamics with model-predictive control.

**Start smaller than the final research claim:** first make a scripted virtual towel fold and log it correctly. That is an engineering milestone, not proof of learning. Next train a simple policy. Only later test whether it follows an unfamiliar human demonstration.

Use rectangular towels, a fixed table and two grasp points first. Define an unfamiliar procedure as a withheld composition/order of known skills. The proposed originality is a controlled comparison plus an evaluated confidence-aware subgoal verifier—not a claim that one-demo folding has never been studied. Foldsformer is directly relevant prior work. [S26]

## 2. Essential vocabulary

| Term | Meaning in this project |
|---|---|
| Episode / rollout | One reset followed by actions until completion, failure or timeout |
| Observation | What the policy can currently sense; not the evaluator’s secret answers |
| Action | A requested tool movement and grasp state |
| Policy | The function choosing actions from observations and the demonstration |
| Demonstration | The one reference example supplied for the current procedure |
| Training | Updating learned parameters using development data |
| Inference | Executing a trained model without fitting it to the test task |
| Zero-update | No test-procedure weight, adapter or prompt tuning; ordinary state estimation/planning is allowed |
| End effector | The robot’s tool or gripper, rather than an individual arm joint |
| Joint space / Cartesian space | Motor/joint positions versus positions in the table/world coordinate system |
| Proprioception | Measured robot/tool/gripper state |
| Segmentation mask | Which image pixels belong to the towel |
| Landmark | A relevant point, such as a visible towel corner |
| Action chunk | Several future actions predicted together |
| DSL | A small, typed language for subgoals, such as grasp, fold and release |
| World model | Here, a compact predictor of how observed cloth state changes after actions |
| MPC | Predict several short candidate futures, execute part of the best plan, observe again and replan |
| Held-out procedure | A composition excluded from development training/tuning |
| Ablation | A controlled experiment removing one component to test its contribution |
| Oracle / privileged state | Simulator truth unavailable to the deployed policy; keep it separate |
| Checkpoint | Saved learned parameters and the configuration needed to use them |
| Manifest | A file listing artifacts, identities, versions, checksums and provenance |

## 3. What you need now, later, and not at all initially

These are proposed resource requests, not vendor-certified minimum requirements or promises that a particular model will fit.

| Resource | Obtain when | Suggested starting provision | Why / acceptance check | Owner |
|---|---|---|---|---|
| Five development accounts | Immediately | Private repository, shared project storage, issue board and faculty access | Every student can clone/read the approved source and access a small sample | All; B coordinates |
| Development laptops | Immediately | Existing laptops; roughly 16 GB RAM is a useful working target | Run notebooks, unit tests and a small data slice; do not buy five GPU laptops | All |
| Linux NVIDIA compute access | Immediately | One compatible lab GPU allocation; 24 GB VRAM is a useful target, not a guaranteed minimum | Run a real CUDA tensor operation and a simulator render | B+D |
| CPU/RAM on compute host | Immediately | Approximately 8 CPU cores and 32–64 GB RAM as an initial request | Measure decoding/data-loader bottlenecks on a pilot | B+E |
| Working storage | Immediately | Pilot quota plus a path toward roughly 1 TB working space and expandable shared storage | Estimate actual data size before a large download/generation job | A+E |
| Backup / durable storage | Immediately | Institution-approved second copy or snapshots | Restore a sample and verify its checksum | E |
| Camera for development videos | Before claiming human-demo transfer | Prefer borrowing the intended calibrated RGB-D camera; ordinary RGB can support only a clearly scoped RGB pilot | Record a usable short sequence with timestamps and known modalities | A |
| GPU-compatible simulator environment | First week | One pinned SoftGym-compatible worker/container or a demonstrated lab alternative | Reset, render, step and export a trajectory | B+C |
| Robot hardware | Request in fall; commission in spring | Supported lab workcell preferred; two useful grasp points for core setup | Reachability, grasp reliability, API and safety review before purchase | A+B, lab staff |
| Second camera | Only if needed | Add after measuring occlusion/depth failures | Demonstrate a benefit rather than copying the old three-camera configuration | A+B |
| Large VLM fine-tuning | Later, optional | None initially | Add only if a small hierarchy demonstrably needs it | E |
| Cloud GPUs / paid experiment services | Contingency | No purchase until lab throughput and policy are known | Quote rate × justified hours; keep sensitive data off unapproved services | B |
| Airflow/Kafka/Kubernetes/full web app | Not needed initially | Ordinary scripts, a run manifest, Parquet and DuckDB | Spend effort on correctness and evidence, not platform breadth | E |

### Storage sizing: calculate before collecting

Your own uncompressed size estimate is:

`episodes × frames per episode × cameras × width × height × bytes per pixel`

For example, 1,000 episodes × 300 frames × 2 cameras × 640 × 480 × 7 bytes for RGB uint8 plus depth float32 is **1,290,240,000,000 bytes, about 1.29 TB**, before masks, checkpoints, duplicates or backups. This is an arithmetic example, not a measured dataset size.

Measure ten actual episodes first. Preserve useful compression, chunk arrays, retain frame/timestamp alignment and avoid dumping every frame as a separate full-resolution image. A 1 TB initial request is not permission to assume all raw data will fit. External datasets can be larger still; Flat’n’Fold’s institutional record describes approximately 2 TB. [S8]

### Budget worksheet to create before procurement

| Item | Quantity | Owned / borrowed / to buy | Required specification | Quote source/date | Unit cost | Shipping/tax/accessories | Approved total |
|---|---:|---|---|---|---|---|---|
| Compute allocation | 1 initial allocation | Confirm with lab | GPU model/VRAM, driver, scheduler and time allowance | Lab manager | Confirm | Storage/usage charges if any | Pending |
| Working and backup storage | As measured | Confirm with lab | Capacity, retention and backup policy | Lab IT | Confirm | Backup/transfer costs | Pending |
| Robot/gripper system | 2 grasp points | Borrow first | Reachability and control interface for chosen towel | Approved supplier/lab | Quote required | Mounts, power, controller, cables, spares | Pending |
| Camera and mount | 1 initially | Borrow first | Verified RGB-D capture, workspace coverage and stable mounting | Approved supplier/lab | Quote required | USB/power/mounting/calibration target | Pending |
| Teleoperation interface | Conditional | Confirm | Bimanual teaching if real demonstration actions will be collected | Approved supplier/lab | Quote required | Controllers/leader arms if chosen | Pending |
| Towels, fixture and consumables | Small pilot set | Reuse where appropriate | Repeatable, recorded sizes/materials | Supplier | Quote required | Gripper material and replacements | Pending |

Do not invent prices or assume college-owned resources have unlimited free usage. Do not place an order until the supported configuration and lab approval are documented.

## 4. Who needs to learn what?

Do these small exercises instead of assigning everyone a month of general robotics reading.

| Student | First concepts to learn | Practical exercise | Evidence of understanding |
|---|---|---|---|
| **A** | Video/depth arrays, masks, camera coordinates, grouped splits | Decode one clip, inspect dimensions/timestamps, overlay a mask and identify missing measurements | Saved figure, dimensions and quality report |
| **B** | Simulator reset/step, tool coordinates, deterministic setup, control limits | Reset a scene twice; execute bounded actions and log observations | Replay and coordinate/limit tests |
| **C** | Trajectories, geometric transformation, supervised dynamics and MPC | Predict next-state displacement on a tiny recorded transition set | Error versus a no-change predictor |
| **D** | PyTorch batches, loss, normalization, sequence padding and action chunks | Overfit a tiny development dataset and save/reload a checkpoint | Falling training loss and identical-shaped predictions after reload |
| **E** | Parquet/SQL, idempotence, typed subgoals and grammar validation | Ingest the same sample twice; reject an invalid fold instruction | Unchanged row count and parser tests |

Everyone must understand train/validation/test separation, one-demo inference, explicit data provenance, PR review and the difference between an engineering smoke test and a research result.

## 5. What already exists versus what must be built

This is based on the inspected local copy, not on possible work elsewhere.

| Item | Current state | What you must do |
|---|---|---|
| Python packaging / Makefile / CI | Present | Reproduce and record checks; resolve versions deliberately |
| Schema and constants | Present, but incomplete for proposed setup | Add two-tool actions, measured state, modality/visibility handling and validated contracts |
| Held-out split guard | Present | Test all training paths; it does not alone prevent inference-time learning |
| Basic metrics and trial loop | Present | Validate scoring, persist full records, enforce action limits, freeze checks and terminal observations |
| Unit tests | Narrow existing coverage | Add integration, data, coordinate, padding and leakage tests |
| Ingestion scripts / loaders | Stubs | Implement one source adapter first |
| Simulator / perception / skills | Scaffolding | Implement adapters and a vertical slice |
| Five concrete policies | Missing | Implement progressively; do not mistake configs for models |
| Smoke test | Intentionally reports missing implementation | Replace with real end-to-end checks after the environment is ready |
| Warehouse / monitoring / EDA release | Not yet the described complete pipeline | Implement and demonstrate actual ingestion, storage, SQL, failure and recovery |
| Physical adapter | Missing | Develop later against approved hardware and measured limits |

## 6. Recommended software architecture

```text
Laptop / core-data environment
  notebooks, validation, reports, manifests, warehouse queries
                |
                | versioned files and documented messages
                v
Modern policy environment <----> isolated simulator worker
  models and evaluation            physics, stepping, rendering
                |
                | same bounded action contract, different adapter
                v
Approved physical robot workstation (spring)
```

**Do not put every dependency into one Python environment.** SoftGym documents a legacy Ubuntu/CUDA setup; current LeRobot v0.6.1 requires Python 3.12+, while this project’s environment/CI currently use 3.10. These are different environments, not a minor missing package. [S1,S4,S5]

| Environment | Purpose | Initial version decision | Keep separate from |
|---|---|---|---|
| `zupa-core` | Existing tests, EDA, data contracts, SQL/reports | Python 3.10 to establish the current project baseline | Legacy simulator libraries |
| `zupa-policy` | ACT/diffusion and learned inference | Candidate: Python 3.12 + verified LeRobot v0.6.1; validate CUDA/codec dependencies on the lab host | Legacy simulator; incompatible GUI OpenCV wheels |
| Simulator worker | SoftGym/PyFlex and rendering | Match a demonstrated compatible build and pin its commit/image digest | Modern training dependencies |
| Optional perception environment | Only if required by an added model’s dependencies | Pin the selected perception model separately | Uncontrolled upgrades of the working policy stack |

This is a proposed compatibility strategy, not a tested lockfile. Passing tests under 3.12 may later justify consolidating core and policy environments; make that a reviewed migration, including CI and dependencies.

# Execution Steps

## Step 1. Establish accounts, source control and decisions

**Lead:** B; **support:** all students.

1. Identify one faculty contact, one lab/IT contact and the person who can approve equipment use.
2. Confirm the canonical **private** repository. The inspected directory is an export without Git history; do not overwrite it or assume it already tracks the remote.
3. If a team repository exists, obtain collaborator access and clone it into a new folder. Reconcile the export through a reviewed commit rather than creating duplicate competing repositories.
4. If none exists, create the approved private team repository, review the import file list and exclude raw data, secrets and large checkpoints before committing.
5. Give the instructor/ISA approved access; do not paste passwords into reports.
6. Establish shared storage, backup, experiment naming and a single issue board.
7. Ratify the towel-first scope, two-grasp-point action space and the difference between public split definitions and sealed test media.
8. Record these decisions in a short project charter. Keep the old proposal as history, rather than silently pretending nothing changed.

**Done when:** every member can access the source and a small dataset, and each work package has an owner and reviewer.

## Step 2. Inventory the lab machine before installing anything

**Lead:** B; **support:** D and lab IT.

Record GPU model/count/VRAM, NVIDIA driver, operating system, CPU/RAM, disk quota, supported container runtime, job scheduler, outbound download policy and session time limits. Ask whether rendering is supported on compute nodes. Do not run large jobs on a login node or change shared drivers.

**RUN AFTER ACCESS — Linux compute-node diagnostics:**

```bash
uname -a
python3 --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -h
df -h
```

A missing GPU on a login node does not prove the allocation has no GPU. Run the check in the approved compute allocation.

Have IT confirm how the NVIDIA Container Toolkit or the lab’s alternative exposes GPUs. The official toolkit involves host/runtime configuration; students should not copy privileged installation commands onto a shared server. [S7]

**Done when:** a checked inventory and approved execution route exist. The PyTorch wheel and simulator build are selected against this inventory—not the other way around. [S6]

## Step 3. Establish the current project and analysis environment

**Lead:** E; **review:** A and B.

Use institution-approved Conda/Miniforge installation if it is not already available. The following creates a fresh environment; it does not modify the existing one.

**RUN AFTER CONDA SETUP — current Mac export path shown; substitute your lab clone path:**

```bash
conda create -n zupa-core python=3.10 pip
conda activate zupa-core
cd /Users/gdhama/Documents/random/zupa-physical-ai-main
python -m pip install -e ".[dev]"
python -m pip install pandas pyarrow duckdb matplotlib jupyterlab huggingface_hub
python -m pip check
python -m pytest -q
python -m ruff check zupa tests scripts
```

These are bootstrap installs, not reproducible version pins. Save successful package versions and environment history after checking them; move approved dependencies into a reviewed environment specification. If lint fails, report and fix the actual baseline issues—do not claim the command passed.

The existing smoke command is real but currently expected to fail:

```bash
python scripts/smoke_test.py
```

It reports that integration is not implemented. Installing packages will not magically build the simulator wrapper.

**After establishing a working baseline, from the ZUPA root:**

```bash
mkdir -p environments
python -m pip freeze > environments/zupa-core.freeze.txt
conda env export --from-history > environments/zupa-core.history.yml
```

Inspect exports for machine-specific paths or authenticated URLs before committing. A pip freeze alone is not a portable simulator/container specification.

**Done when:** another student recreates the baseline and understands which checks pass, fail or are intentionally missing.

## Step 4. Prepare the modern policy environment separately

**Lead:** D; **review:** B.

The verified v0.6.1 package metadata requires Python 3.12 and lists its PyTorch compatibility range; its installation guide recommends a recent PyTorch/codec stack. The guide and metadata serve different purposes. Do not guess that any driver or CUDA wheel will work. Use the official PyTorch selector and selected release documentation, then test on the actual GPU. [S4,S5,S6]

**RUN AFTER COMPATIBILITY REVIEW — source installation outside the ZUPA tree:**

```bash
conda create -n zupa-policy python=3.12 pip
conda activate zupa-policy
mkdir -p "$HOME/zupa-deps"
cd "$HOME/zupa-deps"
git clone --branch v0.6.1 --depth 1 https://github.com/huggingface/lerobot.git lerobot-v0.6.1
cd lerobot-v0.6.1
conda install -c conda-forge ffmpeg
```

Install the lab-approved PyTorch build from the official selector **before the next step**. No universal CUDA install command is supplied because the driver/GPU inventory is unknown.

```bash
python -m pip install -e ".[training,diffusion]"
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); x=torch.ones(2, device='cuda'); print((x+x).cpu())"
lerobot-train --help
```

Inspect dependency resolution and repeat the CUDA test after all installers; they can replace dependencies. Test reading a short real video too. Do not install every optional robot/model package with `[all]` merely because it exists.

**Packaging issue to resolve before integrating ZUPA:** local `pyproject.toml` requires `opencv-python`; the selected LeRobot release uses `opencv-python-headless`. B+D must review and standardize the project’s OpenCV choice and check NumPy/Zarr compatibility before combining packages. Do not use `--no-deps` or force overrides as an unexplained fix. [S5]

The original project code and CI can be migrated in a small tested change, or consumers can remain in separate processes. Never ask a legacy worker to import modern Python schema code it cannot parse.

**Privacy:** explicitly disable automatic policy publishing and online experiment logging for the initial local workflow. The selected policy configuration has a `push_to_hub` setting; set it false. Use `wandb.enable=false` where the training entry point supports it, and inspect dataset-recording/upload settings separately. A private code repository does not automatically make external uploads private. [S27]

**Done when:** the pinned source/commit, resolved package versions, CUDA check and video-decoder check are saved. This is tool installation, not a trained ZUPA policy.

## Step 5. Bring up exactly one simulator

**Lead:** B; **support:** C.

SoftGym provides a relevant cloth-folding environment, but documents an old tested Ubuntu/CUDA stack and container route. Its stock environment also has legacy NumPy/Gym dependencies. Do not downgrade shared lab drivers or install those libraries into `zupa-policy`. [S1,S2,S3]

1. Ask whether the lab already has a working compatible image/machine.
2. Read the upstream README and container instructions with IT. Old container commands are guidance, not proof of compatibility with the current host.
3. Clone the upstream source into a dependencies directory and record the tested commit.
4. Use the lab-approved container/runtime and compile procedure. Save the image digest and build log; do not rely on the mutable `latest` tag for reproduction.
5. Check import, reset and RGB rendering. Then verify actual depth values and coordinate meaning separately.
6. Run the official random-action example inside that configured worker.
7. Save the output and have C independently repeat it.
8. If no usable setup exists by the agreed simulator decision date, make one supported replacement/scope decision with the advisor. Do not develop two simulators or a new physics engine simultaneously.

**RUN ONLY INSIDE THE CONFIGURED UPSTREAM SOFTGYM WORKER, from its repository root:**

```bash
mkdir -p ./bootstrap_output
python examples/random_env.py --env_name ClothFold --headless 1 --num_variations 1 --save_video_dir ./bootstrap_output
```

The flags come from the inspected upstream example. Its output is a random-action visualization, not a learned fold or the ZUPA integration test. [S3]

**TO BUILD — worker bridge:** first export numeric arrays, timestamps and JSON metadata; never pickle executable objects from an untrusted source. For interactive evaluation, B implements a local/sandboxed request-response bridge with `reset`, `step`, `render`, timeouts, sequence IDs, schema version and an explicit shutdown. Use the same interface from modern policies. Keep it on the approved host/network; a public inference service is unnecessary.

**Done when:** one reset/step/render path works and a short trajectory survives export/import with frame units and timestamps intact.

## Step 6. Define the common contract before mass data generation

**Lead:** B; **review:** all five students.

The following is a proposed version-2 contract, not a claim that the current dataclasses implement it. Approve and version it together.

| Object | Required contents | Tests |
|---|---|---|
| Demonstration | Ordered frames; timestamps; available modalities; confidence/visibility; no informative procedure name exposed to policy | Ordering, missing depth, one-demo count, no hidden task ID |
| Observation | RGB/depth where available, calibration, estimated mask/landmarks, two measured tool poses, gripper states, time | Shapes, units, stale frames, missing-data masks |
| Action | Two table-frame translation vectors and grasp/release states; fixed control interval; initially constrained orientation | Left/right identity, finite values, workspace and movement bounds |
| Episode | Demo reference, observation/action sequence, source, split/group metadata, terminal state and outcome | No frame/action misalignment or cross-episode windows |
| Trial record | Versioned scene/demo/checkpoint keys, executed actions, terminal observation, all metrics, interventions and aborts | Persistence, timeouts, complete failure accounting |

An initial constrained action could have shape `(2, 4)`: each row is `(dx, dy, dz, grasp)`. This is a design candidate, not a command to a real motor. The adapter maps it to simulator/robot controls. Keep physical limits subject to lab approval; the old 5 cm constant is not a safety certification.

Write down table origin, axis directions, metre/radian conventions, camera transform direction, camera-to-mask identity, sampling interval and which tool is left. Test known points. Validate whether a raw depth value is metres, millimetres or simulator-specific depth before conversion.

The old 11 demo frames, 16-action chunk and three-camera constants are starting assumptions, not experimentally validated choices. Preserve frame order and contact transitions when sampling demonstrations. A camera resize/crop also changes how intrinsics must be used.

**Done when:** contract tests reject invalid values and all policy owners can read the same valid fixture. Keep evaluator truth in a separate interface rather than merely telling models not to use it.

## Step 7. Obtain one usable data slice, not every dataset

**Lead:** A; **support:** E.

| Source | Useful role | Main limitation | First action |
|---|---|---|---|
| Your simulator | Controllable observations/actions and expert supervision | Synthetic observations do not prove human-video transfer | Generate a small reproducible development pilot |
| Fixed-rig human recordings | Real demonstration input | Consent, calibration, labeling and alignment require work | Obtain institutional approval, then record development procedures |
| Flat’n’Fold | Real garment perception/manipulation data | Large release/access arrangement; action/schema conversion still needed | Request a sample/access and verify modalities [S8] |
| VR-Folding | Garment/hand geometry and simulated interaction | Unity/VR data; hand/mesh arrays are not robot control labels | Inspect the card and a small available sample [S9] |
| BiFold | Language/fold representations and related implementation | Different task/data assumptions; verify dataset terms separately from code | Inspect for a specific hierarchy need, not as a mandatory dependency [S17] |

### Acquisition procedure

1. Record the source identifier, revision, license/terms, contact if needed and intended use.
2. Inspect file names, sizes and actual modalities before downloading a large archive.
3. Download one verified sample if available; do not assume an example link or archive remains accessible.
4. Preserve source bytes under an immutable raw directory and compute checksums.
5. Write a manifest row including source/revision, relative path, hash, size, acquisition time, license reference and allowed use.
6. Decode/inspect the sample. A valid download is not yet usable training data.
7. Only then decide whether the full source is worth its storage and conversion effort.

**RUN AFTER `huggingface_hub` SETUP — fetch the dataset card only:**

```bash
hf download robotflow/vr-folding README.md --repo-type dataset --local-dir data/raw/vrfolding_card_preview
```

This obtains documentation, not episodes or a completed pipeline. The Hub supports selecting files/revisions instead of cloning all large files. The VR card itself contains older download/example references; verify the actual repository and file availability rather than copying its full-clone instructions blindly. [S9,S10]

If no appropriate public sample is accessible, a genuinely generated simulation sample can establish the pipeline, labeled synthetic. Do not claim that synthetic data demonstrate real-human-video acquisition.

**Done when:** a real raw sample, its manifest and an inspected schema exist, or the access blocker and honest alternate source are documented.

## Step 8. Create the storage layout and validation pipeline

**Lead:** A for content; **E** for storage/monitoring.

**PROPOSED layout—these directories/features are not all present yet:**

```text
configs/                      schema, preprocessing, split and experiment versions
 data/raw/                    immutable original files
 data/interim/                decoded/calibrated intermediate artifacts
 data/processed/releases/     immutable validated releases
 data/quarantine/             rejected inputs and reason records
 data/manifests/              versioned provenance and release manifests
 data/catalog/                local warehouse files, not Git
 data/exports/                training-format exports, not Git
 notebooks/                   reproducible development EDA
 environments/                reviewed dependency/build records
 runs/                        training/evaluation artifacts, not Git
 reports/                     selected approved figures and result summaries
```

Paths are relative to the project/storage root; remove the display indentation when creating them. Large data may live on approved shared storage, with manifests resolving portable relative paths.

Update `.gitignore` for new catalog/quarantine/export directories before adding files. Keep permitted small manifests, not raw participant recordings or credentials, in Git.

### Implement preprocessing in this order

1. Inventory files and compute hashes; deduplicate by source/content, not just filename.
2. Decode and validate timestamps, duration, dimensions and corruption.
3. Preserve raw observations. Store transformations as derived artifacts with configuration hashes.
4. Standardize RGB channel order, depth units, missing-depth masks and camera identity.
5. Apply calibrated resizing/cropping and save the corresponding transforms.
6. Align observations/actions using recorded times; document dropped or interpolated records.
7. Estimate masks/landmarks and carry confidence plus visibility. Do not fill unknown landmarks with an apparently valid zero coordinate.
8. Preserve terminal observations. For action chunks, never read targets from the next episode; pad short sequences with an explicit loss mask.
9. Split by episode/session/demonstrator/garment as appropriate, never random adjacent frames.
10. Fit normalization and other learned preprocessing on training data only; reuse it unchanged for validation/test.
11. Write output atomically, then mark the manifest stage complete. Quarantine bad input with a reason; never silently drop inconvenient failures.
12. Rerun and verify unchanged counts/output hashes for unchanged input/configuration.

For small fixtures, numeric NPZ plus JSON is sufficient. For large depth/feature sequences, use a tested chunked-array format. Inspect and pin the format/reader version; the local unbounded `zarr>=2.16` declaration is not evidence of compatibility with every external archive. Do not open a large archive by loading every array into RAM.

**Done when:** counts reconcile from raw to processed data, examples show actual before/after transformations, and a second execution is idempotent.

## Step 9. Build the warehouse and monitoring deliverable

**Lead:** E; **review:** A+B.

Proposed design: store large media/arrays as files, columnar metadata as Parquet and a queryable catalog in DuckDB. DuckDB can query Parquet directly. Confirm with the ISA that this research-scale lake/warehouse meets the rubric’s intended demonstration. [S12]

| Table | Key fields to implement |
|---|---|
| `datasets` | Source/revision/license, acquisition status, manifest hash |
| `episodes` | Episode ID, procedure key, source, split/group IDs, frame count, duration, artifact locations, quality status |
| `quality_checks` | Artifact ID, check name, pass/fail, measured value, reason and checker version |
| `pipeline_runs` | Run ID, stage, input/config hash, start/end, counts, status, error and retry linkage |
| `model_runs` | Model/config/code/data versions, seed, losses, runtime, checkpoint |
| `trials` | Matched trial key, method/checkpoint, outcome, metrics, interventions, terminal artifact |

### Build and prove it

1. Workers write their own validated result shards rather than editing one shared database file.
2. E implements a controlled aggregation process that commits a complete release/catalog.
3. Readers use immutable Parquet snapshots or a catalog copy opened in the appropriate mode.
4. Create SQL coverage/quality summaries and a simple CLI or HTML run-status report.
5. Demonstrate a corrupt-input failure, a recorded reason, a corrected retry and no duplicates.
6. Reconstruct one model’s exact training manifest from recorded release/version keys.

**Concurrency warning:** ordinary in-process DuckDB permits one read/write process, or multiple read-only processes without a writer. Do not let five independent jobs write to one native database on a network share. The proposed single-writer/snapshot design avoids building a separate database service; additional concurrency systems are not required initially. [S13]

**EXAMPLE SQL—only after your pipeline creates the indicated Parquet table:**

```sql
SELECT source, split, quality_status, COUNT(*) AS episodes
FROM read_parquet('data/processed/releases/dev-v001/episodes.parquet')
GROUP BY source, split, quality_status
ORDER BY source, split, quality_status;
```

**Done when:** the demo proves ingestion, transformation, persistent storage, queryability, monitoring and recovery—not merely that a database file exists.

## Step 10. Build a scripted fold and collect valid action supervision

**Lead:** B+C; **support:** A.

1. Use one development towel and one fold. Record the exact scene setup.
2. Reset to a reproducible initial state.
3. Select grasp points using permitted expert-generation state; label that privilege.
4. Execute a bounded approach/grasp, lift, translate, lower, release and settle sequence through the shared action adapter.
5. Save the action actually executed, the observation before it, the next/terminal observation and the effective timing.
6. Replay the saved episode and inspect masks, tool paths and failures.
7. Vary initial state modestly, then repeat. Do not scale a broken expert to thousands of episodes.
8. Produce a small release containing successes and explicitly labeled failures. Choose which outcomes belong in imitation training; retain all for quality/recovery analysis.
9. Pair a demo from one development take with a different rollout of the same procedure. Store provenance so it cannot accidentally become self-conditioning only.

A simulator expert may use particle truth to generate labels. The evaluated learned policy must receive only its declared estimated observations. A successful scripted fold is a baseline/debugging milestone, not learned procedure acquisition.

**Done when:** another student can replay the expert, inspect a complete episode and explain every action’s coordinate frame.

## Step 11. Make real demonstrations usable

**Lead:** A; **support:** B, D and E.

1. Use institution-approved recording/consent procedures; start with development procedures only.
2. Fix camera/table placement and record intrinsics/extrinsics where available.
3. Record the whole procedure: initial cloth state, relevant contacts/substeps and final state. Keep anonymous session/garment/take metadata.
4. Begin with a small pilot. Confirm that cloth and hands are visible and the model can access the intended modality.
5. Start with simple controlled-scene perception; add a pretrained segmentation model only if measured failures justify it.
6. If using SAM 2, pin its code/checkpoint and record the prompt mechanism. Interactive masks on test videos are extra human input unless the protocol explicitly allows them equally. SAM 2 is a useful segmentation tool, not a complete landmark/procedure interpreter. [S19]
7. Estimate visible corners/edges and confidence; examine identity switches during folding. Hidden material identity is not magically recoverable from a silhouette.
8. Align camera/table frames and normalize demonstration geometry to the target workspace. A planar mapping cannot reconstruct arbitrary lifted 3D motion from RGB alone; add measured depth or narrow the claim.
9. Save an overlay of the inferred demonstration, then inspect the corresponding simulated interpretation.
10. Test correct, wrong and absent demonstrations. If behavior ignores the demonstration, the central claim is not established.

OpenCV provides camera-calibration and geometric-estimation functions, but the team must acquire and validate its own calibration observations. Merely calling a calibration API does not prove accurate robot coordinates. [S20]

**Done when:** at least one actual development human video reaches a policy through the same automated conditioning path intended for testing. Until then, label results simulated-demo-conditioned.

## Step 12. Train the first learned model progressively

**Lead:** D; **support:** C; **data:** A+E.

The first objective is not a large transformer. It is a correctly aligned supervised-learning loop whose outputs can execute.

1. Load a tiny development training set and visualize one observation/action pair.
2. Fit normalization on the training subset; test inverse conversion back to physical/simulator units.
3. Train a small behavior-cloning model as a debugging reference. Overfit a handful of episodes before expanding data.
4. Ensure losses ignore padded actions and never cross episode boundaries.
5. Save/reload the model; verify equivalent predictions within an appropriate numeric tolerance.
6. Run through the real simulator adapter. A low offline action loss alone is not folding success.
7. Integrate ACT as the first main learned family, retaining the same data/safety contract.
8. Add an ordered demo encoder and explicitly connect its tokens/features to action prediction. Stock ACT does not automatically solve unfamiliar human-demo conditioning. [S14]
9. Train with demo/rollout pairs from different development episodes of the same procedure; prevent task-name shortcuts.
10. Evaluate on validation episodes and save both successful and failed rollouts.
11. Run correct-demo, shuffled-demo and no-demo comparisons.
12. Scale examples/resolution/batch size only after the entire path works. Profile memory and data loading before requesting more GPUs.

**LeRobot export is a separate implementation task.** Its dataset format uses tabular signals, visual data and metadata; pointing a generic training command at arbitrary ZUPA NPZ/Zarr files is not sufficient. E+D implement and test a versioned converter, or D writes a dataset wrapper for the selected training code. Check episode boundaries, state/action features, timestamps and training-only normalization. [S11]

No finished ZUPA training command is supplied because the loader, exporter and demonstration-conditioned policy are not implemented yet. After implementing a command, document its exact invocation, data version and expected output.

**Done when:** a saved learned policy executes through the shared harness and has measured validation results plus demonstration-dependence evidence.

## Step 13. Add the remaining method families without rebuilding everything

### 13.1 Trajectory reference — C

1. Pin the official DITTO code and isolate its dependencies.
2. Use its provided evaluation/preprocessed inputs to establish a reproduction baseline.
3. Record configuration differences and failures; the upstream project documents reproduction caveats. [S15]
4. Adapt its trajectory representation to the restricted cloth/control interface only with explicit documentation.
5. Keep the original reproduction result separate from cloth task-success results.
6. Stop the reproduction spike at the agreed limit; do not block the other students indefinitely.

### 13.2 Diffusion — D, E reviewing

1. Reuse the same demo encoder, training release, action representation and evaluator as ACT.
2. Integrate a diffusion action head rather than an unrelated new perception stack. Diffusion Policy provides the relevant action-generation approach. [S16]
3. Start with a small fixed sampling budget.
4. Validate every generated action against the same bounds.
5. If using multiple candidate samples, choose with a declared inference-time rule—not the evaluator’s hidden success target.
6. Compare success and latency, not success alone.

### 13.3 Hierarchy and proposed improvement — E, A+C supporting

1. Define a tiny typed language for grasp, fold, smooth and release with explicit arguments.
2. Build grammar tests and deterministic development examples.
3. Use development labels to train/test a small temporal parser or classifier mapping demo observations to ordered subgoals; consider a VLM only if necessary.
4. Build skill execution separately from video understanding. Handing a correct plan to the skill runner is an executor test, not evidence of demo interpretation.
5. Add the confidence-aware verifier: check subgoal completion; continue, retry within budget or abort.
6. Retain an otherwise identical verifier-off version.
7. Measure parsing validity, order error, execution success and retry cost. BiFold is useful related work, not a plug-in substitute for this video-to-procedure interface. [S17]

### 13.4 Compact world model and MPC — C, B+D/E supporting

1. Choose a compact observed state: estimated cloth features/landmarks, visibility and measured tool/gripper state.
2. Train `(state, action) -> next_state` on development transitions.
3. Compare one-/multistep prediction against a no-change or simple motion reference.
4. Extract **ordered target states from the single demo** using a frozen, documented module.
5. Score bounded short candidate action sequences against those targets; execute a short part, reobserve and replan.
6. Restrict candidate count/horizon by measured latency; prevent plans outside the shared action envelope.
7. Track prediction divergence and recovery attempts. AdaFold is relevant learned-dynamics/folding prior art; a huge generative video model is not required for this proposed implementation. [S18]

**Done when:** every condition accepts the same information and runs through the same harness, with disclosed differences in pretraining/skills/compute. Call it a matched-condition systems comparison, not proof that only architecture differs.

## Step 14. Complete tests and instrumentation before final evaluation

**Lead:** B; **each owner tests their component.**

| Test family | Minimum checks | Owner |
|---|---|---|
| Schema/coordinates | Units, left/right identity, transform direction, invalid/missing values | B+A |
| Data integrity | Duplicate processing, corruption, timestamp alignment, no cross-episode windows | A+E |
| Splits/normalization | Procedure/session separation, train-only statistics, sealed media access | A+B |
| Simulator/control | Reset reproducibility within declared tolerance, action bounds, stale/invalid action handling | B+C |
| Learned policies | Padding mask, save/reload, wrong-demo response, output shape/bounds | D/E/C |
| Frozen inference | State dictionary including buffers unchanged across reset and rollout; no optimizer/training mode | B with each owner |
| Scoring | Positive and negative examples, occlusion handling, terminal-state persistence | B+A |
| Pipeline failure | Quarantine, restart, idempotent rerun, complete lineage | E+A |
| Experiment logging | Model/config/data/environment hashes, demo key, initial scene, runtime, aborts | B+E |
| Physical safety | Lab-approved commissioning checklist and control/calibration checks | A+B with lab staff |

Use evaluation mode and inference without gradients where appropriate, but also test frozen state; documentation alone is not enforcement. MPC can optimize an action sequence without fitting the policy’s learned parameters.

Seeds are necessary but not sufficient for cross-machine bitwise identity. PyTorch explicitly warns that reproducibility is not guaranteed across releases/platforms. Pin the stack, save initial states and define reasonable comparison tolerances. [S25]

**Done when:** a non-author can reproduce a short run from its manifest and explain all failures.

## Step 15. Define success and freeze the study

**Lead:** B; **data custody:** A; **review:** all.

1. Ratify the scoped task grammar and development/withheld compositions before testing. Do not pad the task count with equivalent names.
2. Prepare genuine training, validation and reserved seen-procedure test episodes for the fall data deliverable.
3. Separately seal final demonstration media, initial states and reference annotations for the spring withheld-composition study.
4. Keep semantic procedure IDs, filenames, expert stages and evaluator targets out of policy inputs; enforce this through a sanitized policy-facing object.
5. Reconcile the existing 0.75 versus 0.70 IoU assumptions using development evidence. Neither is official just because it appears in a file.
6. Validate scoring on both successes and failures. Use final-shape overlap, relevant edge/landmark alignment and sequence/layer checks where procedures would otherwise look identical.
7. Treat hidden/uncertain landmarks according to a fixed rule, not as automatically correct; report false positives and unscorable cases.
8. Freeze weights, preprocessing, prompts, grammar, action/sampling budgets and score thresholds.
9. Choose hardware methods on development results, not final test outcomes.
10. Publish the internal experiment manifest and decision rules before running the sealed tests.

**Done when:** someone not writing a model can audit what is available at inference and reproduce the success decision.

## Step 16. Run the simulation comparison

**Lead:** B coordinates; **C/D/E run their method allocations; A audits/labels.**

Use the detailed plan’s proposed local suites: L0 familiar procedures/new executions; L1 initial-pose shifts; L2 towel appearance/material/size shifts; L3 withheld compositions. They are not claimed to be an externally standardized difficulty ladder.

1. Profile a small development pilot for runtime, memory and variance.
2. Fix matched demo choices and scene states across methods.
3. Run each scheduled trial, including failures and timeouts; record startup/conditioning time separately if the loop timer excludes it.
4. Apply a preregistered rule distinguishing infrastructure failures from policy failures.
5. Aggregate per-procedure and overall results; report paired uncertainty and actual denominators.
6. Add the focused disturbance screen and verifier-off ablation.
7. Replicate training seeds on a declared subset or the full study if budget permits; scene seeds are not training replications.
8. Do not tune on held-out results. A validity bug requires versioned, uniform reruns of affected conditions and disclosure.

Planning budget from the existing plan: 1,200 primary + 150 perturbation + 60 verifier-off episodes = 1,410 before additional replications/ablations. Profile before committing. Three withheld compositions support conclusions about this benchmark, not all possible folding procedures.

**Done when:** result tables trace to a complete frozen manifest, with errors, limits and negative results retained.

## Step 17. Procure, commission and evaluate physical hardware

**Lead:** A+B; **support:** C and approved lab staff. **This is not an unsupervised motor-control recipe.**

### 17.1 Capability-based bill of materials

| Component | Proposed quantity | Required decision before purchase |
|---|---:|---|
| Supported manipulation system | Two useful grasp points | Demonstrate required reach, lift height, grasp reliability and non-colliding paths for the chosen towel |
| Grippers and contact material | One per controlled tool | Verify cloth grasp/release without relying on simulator attachment magic |
| RGB-D camera | One initially | Check coverage, depth quality, host support and timestamped capture |
| Stable camera/robot mounts | As required | Prevent calibration movement; verify mounting with lab staff |
| Work table and controlled background | One | Match reachable workspace and repeatable initial placement |
| Teleoperation equipment | Conditional | If using bimanual leader-following, budget the complete paired setup |
| Controller/USB/power/cabling | Per supported kit | Obtain the correct approved supplies/adapters; do not mix guessed ratings |
| Calibration target and measurement tools | One set | Measure camera/table/tool alignment independently |
| Stop/isolation and workspace controls | Lab-defined | Approved emergency/normal stop behavior, boundaries and supervision |
| Storage, towels and consumables | Measured pilot need | Dataset capacity, spare cloth/gripper materials and backups |

Prefer an existing supported lab workcell. SO-101 is a candidate, not an automatic purchase recommendation. Its official instructions require assembly, motor configuration and calibration. The supported bimanual follower/leader implementations compose left and right devices; a complete bimanual leader-following setup is not one follower/leader pair. [S21,S22,S23]

### 17.2 Commission in this order

1. Get lab approval, training and a named supervisor. Review manufacturer/setup instructions for the exact hardware revision.
2. Verify assembly, mounts, supplies, cabling and accessible stop controls with staff before powered motion.
3. Perform the manufacturer’s configuration/calibration procedure under supervision.
4. Read measured state and verify left/right identity and communication timeouts.
5. Validate bounded no-cloth motion in the approved workspace; confirm invalid/stale command handling.
6. Calibrate camera intrinsics and camera/table/robot transforms using measured reference observations.
7. Record RGB and depth independently and verify units/invalid-depth behavior. LeRobot’s camera interface distinguishes color and depth reads; a color frame alone does not establish RGB-D capture. [S24]
8. Demonstrate safe grasp/release and scripted single folding before autonomous policy execution.
9. Collect real development data and adapt perception/controller/model only on development procedures.
10. Freeze task-specific adaptation and settings before final physical testing. Ordinary predeclared calibration/safety checks are logged, not used for test-driven model tuning.
11. Deploy the chosen frozen policy through the same bounded adapter. Have the approved operator supervise; retain all interventions and aborts.
12. Compare the preselected reference and learned method on the preselected procedures; score videos using the fixed physical protocol.

Target from the plan: two procedures × two methods × ten attempts = 40 recorded attempts, conditional on safety and throughput. Include a reserved familiar composition and a withheld composition if feasible, and report them separately. If only familiar folds work, label the result seen-procedure transfer. Do not call development adaptation zero-adaptation sim-to-real.

**Done when:** the physical result has a safe, repeatable protocol and honest limitations—not merely an attractive successful video.

## Step 18. Package the assessment and research evidence

**Lead:** rotating coordinator; **every student supplies their own artifacts.**

| Assessment | Evidence to prepare | Main contributors |
|---|---|---|
| Workbook 1, Oct 7 | Measurable requirements, resources/quotes, WBS/Gantt/PERT, surveys, actual extraction/cleaning/EDA | All; A+E pipeline |
| Progress Report 2, Oct 22 | Actual progress, issue/decision minutes, completed artifacts and remaining blockers | All; B integrates |
| Workbook 2, Nov 11 | Six data stages with samples/statistics; five model proposals; innovation/evaluation design; source-to-warehouse demo | A+E data; C/D/E models; B evaluation |
| Final report/slides, Dec 7 | Traceable dataset/pipeline, model prototypes/results, comparisons, requirements, limitations, references | Every owner writes their section |
| Presentation/demo, Dec 8 | Ingestion, transformations, SQL storage, monitoring/recovery, reference and learned prototype | Every student presents a segment |
| Spring deliverables | Locked comparison, improvement ablation, physical evidence if gates pass, reproducible archive | All; dates depend on 298B rubric |

Use real outputs rather than unsupported completion percentages. Include functional, nonfunctional and stakeholder/business-facing requirements where the final rubric asks for them. Keep citations consistent and the repository private until permitted. The instructor must be able to access artifacts without receiving passwords in the report.

# Practical Appendices

## A. Implementation queue: files and features that are not ready yet

These are proposed work items, not claims that the filenames or CLIs already exist. Exact names can be ratified during implementation.

| Work item | Owner / reviewer | Intended location or artifact | Completion test |
|---|---|---|---|
| Two-tool and modality-aware contract | B / all | Existing `zupa/interfaces/` plus validators | Invalid frame/unit/shape cases rejected |
| Source adapter | A / E | Existing `scripts/ingest_*.py`, replace one stub first | Real sample read and manifest generated |
| Release/split builder | A / B | New data release utility | Group separation and train-only statistics verified |
| Warehouse aggregator | E / A | New catalog/aggregation utility | Idempotent rerun and reconciled counts |
| Status/quality report | E / B | New pipeline report utility | Controlled failure and recovery visible |
| Simulator worker bridge | B / C | `zupa/envs/` and separate legacy-worker entry point | Reset/step round trip, timeout and shutdown tests |
| Scripted expert/skills | C+B / E | `zupa/skills/` and generation utility | Replayed fold and valid action labels |
| Perception and alignment | A / B | `zupa/perception/` | Annotated validation examples and transform checks |
| Paired dataset/exporter | E+D / A | New dataset adapter/converter | No cross-episode targets; demo/rollout pairing verified |
| Demo-conditioned ACT | D / C | `zupa/models/` | Tiny overfit, rollout, save/reload and wrong-demo tests |
| Diffusion policy | D / E | `zupa/models/` | Same encoder/data interface; sampling and bound checks |
| Hierarchy/verifier | E / C | `zupa/models/`, DSL and skills | Parse/order errors and matched verifier ablation |
| Dynamics/MPC | C / B | `zupa/models/` | Prediction reference, demo targets and bounded closed-loop actions |
| Complete evaluation runner | B / method owners | `zupa/eval/` plus a new CLI | Frozen-state, terminal-state and manifest checks |
| Physical adapter | B+A / lab staff | New approved hardware adapter | Commissioning gates and complete execution logs |

## B. First working session: what each person should do

| Student | First concrete task | Do not start with |
|---|---|---|
| A | Inspect one actual data sample and produce dimensions, examples and missingness | Downloading every dataset or training a giant segmentation model |
| B | Inventory the lab machine and establish the simulator compatibility route | Blindly installing drivers or assuming a laptop render proves lab compatibility |
| C | Inspect the original reference reproduction and help one simulator/control test | Making perfect baseline reproduction a dependency of all other work |
| D | Reproduce core tests; establish policy environment and a tiny supervised batch | Multi-day training on unvalidated data |
| E | Build a manifest/quality table and idempotent one-sample ingestion path | A production-scale orchestration/dashboard system |

For the immediate October 7 deadline, prioritize a genuine small pipeline, documented requirements and a realistic proposal. The full guide is a two-semester build sequence, not a two-day installation checklist.

## C. Common failures and what to do

| Symptom | Likely check | Response / owner |
|---|---|---|
| LeRobot will not install under Python 3.10 | Selected release’s Python requirement | Use the separate policy environment; do not break the core baseline — D+B |
| CUDA is unavailable after installation | GPU allocation, driver, wheel and dependency replacement | Recheck on compute node after every major install; ask lab IT — B+D |
| Simulator imports or rendering crash | Legacy build, runtime, graphics/headless support | Isolate worker and use a demonstrated compatible image — B+C |
| `cv2` behaves inconsistently | Multiple OpenCV wheel variants in one environment | Choose one compatible variant in a reviewed dependency change — B+D |
| Video decoder import fails | FFmpeg/TorchCodec/PyTorch/platform compatibility | Test one short clip in the pinned environment before full ingestion — D+E |
| External archive does not match README | Revision, stored format, modality or stale link | Inspect actual sample; record mismatch; do not invent missing fields — A |
| Warehouse locks / conflicting writes | Several processes writing one native DuckDB file | Use staged shards, one aggregator and immutable reader snapshots — E |
| Training loss improves but folding fails | Target alignment, normalization, execution latency, covariate shift | Replay a batch/action conversion and inspect real rollouts — D+B |
| Different demos produce the same behavior | Conditioning path disconnected or task shortcut | Run shuffled/no-demo tests and remove informative metadata — D+E |
| MPC knows the answer suspiciously well | Hidden evaluator target or manually provided subgoals | Trace policy input; derive targets only from the demo — C+B |
| Metric approves clearly wrong folds | Silhouette ambiguity, ignored hidden landmarks, wrong stage order | Revise on development labels, then freeze before testing — B+A |
| Real movement misses visible target | Frame direction, units, calibration drift, reachability | Stop autonomous trials; revalidate approved development/calibration procedure — A+B |
| Repository looks complete but commands fail | README lists future files or script is a stub | Consult implementation queue and mark status honestly — all |

## D. Completion checklist

- [ ] Everyone can explain the research question and zero-update rule.
- [ ] One private canonical source repository and approved shared storage are established.
- [ ] Lab inventory, GPU allocation and container route are documented.
- [ ] Core, policy and simulator environments are separate and reproducible.
- [ ] Real sample acquisition, cleaning, EDA and provenance are demonstrated.
- [ ] Warehouse queries, failure monitoring and idempotent reruns work.
- [ ] Two-tool coordinates, action bounds, depth units and timestamps are tested.
- [ ] A scripted simulated fold is reproducible.
- [ ] Paired demo/rollout supervision has correct splits and normalization.
- [ ] A learned prototype executes and demonstrably uses the demo.
- [ ] All main methods have valid, documented interfaces and measured status.
- [ ] Scoring is validated on positive and negative development cases.
- [ ] Sealed test media and policy-facing inputs prevent task/goal leakage.
- [ ] Final experiments preserve failures, versions and uncertainty.
- [ ] Hardware is approved, calibrated and scripted before policy trials.
- [ ] Reports and demos are backed by reproducible artifacts, not intended work.

## E. Primary sources and what they support

Sources were checked for this guide on October 5, 2026. Versioned code is preferred over moving main-branch examples. Hardware capacity targets, staffing, sample counts and proposed interfaces are project recommendations, not quoted vendor requirements. Links are shown as code so they can be copied directly.

| ID | Primary source / use | Address |
|---|---|---|
| S1 | SoftGym README: legacy setup and environments | `https://github.com/Xingyu-Lin/softgym` |
| S2 | SoftGym container instructions | `https://raw.githubusercontent.com/Xingyu-Lin/softgym/master/docker/docker.md` |
| S3 | SoftGym random-action example and flags | `https://raw.githubusercontent.com/Xingyu-Lin/softgym/master/examples/random_env.py` |
| S4 | LeRobot v0.6.1 installation guidance | `https://huggingface.co/docs/lerobot/v0.6.1/en/installation` |
| S5 | Exact LeRobot v0.6.1 dependency/extra declarations | `https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/pyproject.toml` |
| S6 | Official PyTorch installation selector | `https://pytorch.org/get-started/locally/` |
| S7 | NVIDIA Container Toolkit installation responsibilities | `https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html` |
| S8 | Flat’n’Fold institutional data/access record | `https://researchdata.gla.ac.uk/1881/` |
| S9 | VR-Folding dataset card and actual described modalities | `https://huggingface.co/datasets/robotflow/vr-folding` |
| S10 | Hugging Face selective/revision-aware downloads | `https://huggingface.co/docs/huggingface_hub/guides/download` |
| S11 | LeRobotDataset v3 structure and adapter considerations | `https://huggingface.co/docs/lerobot/v0.6.1/en/lerobot-dataset-v3` |
| S12 | DuckDB Parquet reading/writing | `https://duckdb.org/docs/current/data/parquet/overview` |
| S13 | DuckDB native-file concurrency constraints | `https://duckdb.org/docs/current/connect/concurrency` |
| S14 | ACT architecture and available implementation | `https://huggingface.co/docs/lerobot/main/en/act` |
| S15 | DITTO official reproduction code and caveats | `https://github.com/robot-learning-freiburg/DITTO` |
| S16 | Diffusion Policy original project | `https://diffusion-policy.cs.columbia.edu/` |
| S17 | BiFold official implementation | `https://github.com/Barbany/bifold` |
| S18 | AdaFold learned-dynamics/folding prior art | `https://adafold.github.io/` |
| S19 | SAM 2 official code, installation and inference | `https://github.com/facebookresearch/sam2` |
| S20 | OpenCV calibration/geometry reference | `https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html` |
| S21 | SO-101 assembly, configuration and calibration | `https://huggingface.co/docs/lerobot/main/en/so101` |
| S22 | Versioned bimanual leader implementation | `https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/src/lerobot/teleoperators/bi_so_leader/bi_so_leader.py` |
| S23 | Versioned bimanual follower implementation | `https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/src/lerobot/robots/bi_so_follower/bi_so_follower.py` |
| S24 | LeRobot color/depth camera interface | `https://huggingface.co/docs/lerobot/main/en/cameras` |
| S25 | PyTorch reproducibility limits and controls | `https://docs.pytorch.org/docs/main/notes/randomness.html` |
| S26 | Foldsformer prior work | `https://arxiv.org/abs/2301.03003` |
| S27 | Versioned policy configuration, including publishing control | `https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/src/lerobot/configs/policies.py` |

**Local evidence:** `rubric`, `README.md`, `pyproject.toml`, `environment.yml`, `Makefile`, `.github/workflows/ci.yml`, `zupa/interfaces/`, `zupa/eval/`, `scripts/smoke_test.py`, and the two existing semester-plan documents. The source implementation was inspected, not completed or modified while creating this guide.
