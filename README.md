# ZUPA — Zero-Update Procedure Acquisition

*Learning Unseen Manipulation Procedures from a Single Human Video*

**Team 4 · DATA 298A/298B · San José State University**
Akotiya · Dugyala · Lad · Verma · Waghu

---

## What this is

A robot is shown **one** human video of a folding procedure it has never seen. With its weights
**frozen** — no gradient updates, no fine-tuning, no adapter fit — it must perform that procedure.

We implement five policy representations and run them under identical data, embodiment, sensors,
action limits, and evaluation, so that **architecture is the only free variable**.

Garment folding is the **testbed**, not the subject: cloth admits no canonical 6-DoF pose, so no
method can succeed by pose-conditioned trajectory replay. That makes folding a *fair* test of the
claim rather than merely a hard task.

## How it works

![ZUPA workflow: offline development on the left, zero-update inference and shared evaluation on the right](docs/original_understanding/diagram/zupa-workflow.svg)

![ZUPA 2-Hand (14-D Bimanual) System & Model Architecture](docs/figures/model_architecture_design.png)

![ZUPA Serverless Parquet Warehouse ER Diagram](docs/figures/warehouse_er_diagram.png)

Everything left of the divide happens **before** testing, where weight updates are allowed. Everything right of it runs with **frozen weights** on a procedure the model has never seen: one demonstration in, identical observation and action limits for all five methods, one shared evaluation harness out.

## The five conditions

| | Representation | Hypothesis under test | Owner |
|---|---|---|---|
| **Baseline — DITTO** | object-motion trajectory | does trajectory-level transfer survive a deformable object? | R2 |
| **Model 1 — ACT/VLA** | direct action chunks | can end-to-end prediction execute a new procedure? | R2 |
| **Model 2 — Diffusion** | distribution over trajectories | does multimodal generation help when many motions are valid? | R3 |
| **Model 3 — Hierarchical** | semantic DSL subgoals | does intent decomposition generalize to unseen procedures? | R4 |
| **Model 4 — World model + MPC** | predicted cloth states | does predictive replanning improve robustness and recovery? | R5 |

The baseline is **not** one of the four models.

## The rule that defines the project

> Exactly one demonstration at inference time. The demo may condition perception, planning, and
> action generation — it may **never** produce a gradient update for the test procedure.

This is enforced in code: `zupa.interfaces.loaders.assert_not_heldout` raises if a held-out
procedure is requested for a training split.

## Quickstart

```bash
git clone https://github.com/vvidushi/zupa-physical-ai.git
cd zupa-physical-ai
conda env create -f environment.yml && conda activate zupa
make install
make test
make smoke      # Gate 1 — currently fails by design, see docs/WORKFLOW.md
```

## Train Model 1 on the GPU lab (one command)

`scripts/Model_1/run_m1.py` downloads the development release from Azure, checks its manifest, catalogs,
and episode bundles, trains, and uploads checkpoints and logs to `results-private/model_1/<run_id>/`.
It does not download sealed evaluation data. The optional hand-annotation package is not needed by Model 1.

```bash
pip install -e ".[models,warehouse]"
cp scripts/warehouse_design/azure_warehouse/.env.example scripts/warehouse_design/azure_warehouse/.env
# edit .env: AZURE_AUTH_MODE=sas (+ URL/token) or connection_string, or `az login` for Entra ID
python scripts/Model_1/run_m1.py --release prod-v1 --epochs 60 --data-dir /scratch/$USER/zupa --device cuda
```

Watch progress in the console, `runs/model_1/<run_id>/train.log`, or `metrics.jsonl` (one JSON line per
epoch). Outputs: `best.pt` (lowest val L1), `last.pt` (resume with `--resume`), `config.json`.
Azure access needs read/list on `team-dev` and read/list/write on `results-private`. Install ImageNet
ResNet-18 weights on the node or allow the first run to download them. `--no-pretrained` uses a randomly
initialized encoder and is intended for offline testing; it is not equivalent to the pretrained experiment.
Checkpoints contain the encoder weights, and cached features are tied to the encoder and release manifest.
The process exits with an error if the final results upload fails; local files remain available for recovery.
For resume, keep `last.pt` and `best.pt` together, pass `--resume /path/to/last.pt`, use the same model,
split and batch settings, and set `--epochs` to the desired total number of epochs.
Useful flags: `--no-upload`, `--no-pretrained`, `--no-demo` (ablation), `--device cuda:1`.
Load a trained policy with `Model_1.policy.load_policy("best.pt")`.

## Layout

```
configs/                experiment + model configs; splits.yaml is FROZEN
pipeline_demo_data/     small sample data used by docs/TA_Demo/ (full data & results live in Azure Blob)
scripts/                ALL code, library modules, training & warehouse notebooks (CLI: scripts/main.py)
  main.py               unified CLI (smoke | eval | train | ditto | warehouse)
  warehouse_design/     schemas.py, azure_warehouse/, local_sample/ (Stage + Gold 80/10/10 sealed test)
  Model_1/              14-D bimanual ACT (run_m1.py = the one script to run; policy.py, train.py)
  Model_3/              Hierarchical DSL + VLM LoRA (dsl.py, parser.py, policy.py, train_m3_lora.py)
  ditto_baseline/       DITTO geometry/policy, Table II & Flat'n'Fold evaluation/analysis scripts
  interfaces/           shared contracts (constants.py, schema.py, loaders.py, base.py, encoder.py)
  envs/                 cloth simulator (SoftGymClothSim, GridClothSim, ClothEnv, scripted.py)
  eval/                 harness.py, metrics.py, gate1.py, run.py, success_rule.py, label_success.py
  skills/               low-level motion primitives (primitives.py)
tests/                  domain-organized pytest suites (runner: tests/main.py)
docs/                   architecture, strategy, figures, TA_Demo, and workflow docs
```

## Ground rules

1. **No model code before `interfaces/schema.py` is merged.** If two people build against
   different observation or action formats, the comparison is meaningless and the project
   premise collapses.
2. **`configs/splits.yaml` is frozen.** The three held-out procedures are not looked at, not
   debugged against, and not plotted until 298B Phase 7.
3. **The evaluation harness is built before the models**, so it is structurally hard to tune
   against the test set.
4. **Data is never committed.** `data/manifests/` holds file lists, checksums, licenses, and
   acquisition dates.

## Baseline reference

Heppert, N., Argus, M., Welschehold, T., Brox, T., & Valada, A. (2024).
*DITTO: Demonstration Imitation by Trajectory Transformation.* arXiv:2403.15203v2.

Reproduction target — **Table II**, relative trajectory pose errors:

| Corresp. | Detection | Rot [rad] | Trans [m] |
|---|---|---|---|
| **LoFTR** | **–** | **0.2226** | **0.0387** |
| RAFT | – | 0.2243 | 0.0401 |

Note: DITTO reports **no quantitative task-success rates** — Section IV-D is qualitative prose.
Our garment success numbers for DITTO are therefore a contribution, not only a reproduction.

## Plan

See **[docs/WAREHOUSE_DESIGN_STRATEGY.md](docs/WAREHOUSE_DESIGN_STRATEGY.md)** and
**[docs/original_understanding/Astra/298B_MASTER_PLAN.md](docs/original_understanding/Astra/298B_MASTER_PLAN.md)**
for the warehouse strategy, data-loading pipeline, diagrams, gates, and timeline.

| Phase | When | Outcome |
|---|---|---|
| 0 Unblock | Week 1 | repo, env, Linear, hardware go/no-go |
| 1 Interfaces + sim | Weeks 1–3 | data contract, success function, SoftGym, eval harness → **Gate 1** |
| 2 Data | Weeks 2–6 | Flat'n'Fold, FoldDemo-60, ~2500 SoftGym episodes |
| 3 Baseline | Weeks 3–6 | DITTO Table II reproduced, cloth failures attributed → **Gate 3** |
| 4 Models | Weeks 5–9 | Model 1 complete; Models 2–4 prototyped |
| 5 Close-out | Weeks 9–10 | L0 fold in simulation, 298A report |
| 6–9 | 298B | complete M2–M4, L0–L3 comparison, perturbations, failure taxonomy |

## License

TODO — agree as a team before the first public release.
