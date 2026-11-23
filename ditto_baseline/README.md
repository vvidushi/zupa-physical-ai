# DITTO baseline reproduction

**Status of all DITTO work (Table II, Flat'n'Fold human demos): see
[REPORT.md](REPORT.md).** This README covers the Table II setup (298-66).

These scripts reproduce the rigid-object **Table II relative trajectory pose**
result with the authors' code and data. They do not evaluate ZUPA cloth success.
The target for LoFTR without CNOS is 0.2226 rad rotation error and 0.0387 m
translation error. The upstream repository notes that its current task split
and metrics differ from the paper, so record and explain any mismatch.

Run these on a Linux machine with an NVIDIA GPU, enough disk space for the
archive plus its extracted contents, Git, Conda, and curl. The setup installs
the upstream DITTO repository, its FlowControl dependency, and a CUDA PyTorch
build. It has not yet been validated on the eventual GPU machine.

From the ZUPA repository root:

```bash
bash ditto_baseline/setup_linux.sh
bash ditto_baseline/download_data.sh
bash ditto_baseline/run_table_ii.sh
```

The default CUDA wheel index targets CUDA 12.1. Override it with
`DITTO_TORCH_INDEX_URL` if the GPU machine needs another PyTorch build. If the
official data server fails, keep the downloaded partial archive and retry the
download script; do not extract until its `tar -tzf` check succeeds. The official
dataset URL is in `download_data.sh`.

Source and dataset stay under ignored `data/raw/`; run logs and results stay
under ignored `runs/ditto/`. The run folder saves the DITTO commit, Python and
package versions, GPU details, logs, raw YAML, and a `summary.json` comparison.
Inspect `evaluation.log` and `results/single_runs/` for failed episodes before
reporting the means. Record the number of failed episodes and any split or
metric differences in the reproduction report.

Official source: https://github.com/robot-learning-freiburg/DITTO

## Linear tracking

This folder covers `298-66`, due October 31, 2026. Status: **partial
reproduction.** The pipeline ran end to end on an RTX 5080 (WSL2 Ubuntu 22.04,
47 of 47 episodes, no crashes). Under the paper's protocol the medians agree
with Table II, but the means are about 2x the paper's. The cause is unresolved.

## Measured results

LoFTR without CNOS (the target), pooled over all timesteps of all comparisons
(178 comparisons per method in run 2, 166 in run 1 where `tennisball_cup` is
split). Paper values are Table II of Heppert et al. 2024 (arXiv:2403.15203v2).

| Run | Protocol | Mean rot. | Mean trans. | Median rot. | Median trans. |
|---|---|---|---|---|---|
| Paper | Table II | 0.2226 rad | 0.0387 m | n/a | n/a |
| Run 2 (primary) | Paper's per-timestep metric, `tennisball_cup` merged | 0.4685 rad | 0.0871 m | 0.2496 rad | 0.0472 m |
| Run 1 | Upstream's current default metric | 0.4282 rad | 0.0492 m | 0.2079 rad | 0.0277 m |

- Under the paper's protocol, the pooled medians of all four paper methods fall
  inside our 95% bootstrap interval for 7 of 8 values. The exception is LoFTR
  translation (ours 0.047 m, interval 0.041-0.055 m, paper 0.039 m).
- The authors' notebook (`notebooks/eval/poses.ipynb`) reports a mean, and the
  paper does not say which statistic Table II uses. The median agreement was
  found after comparing several aggregations, so treat it as a hypothesis.
- The mean is inflated by a heavy tail: about 13% of timesteps have rotation
  error above 1 rad (worst task `pour_ttballs_cup_gray_bowl`, 1.24 rad), and
  the console logs 81 "Ransac Failed" lines in run 2.
- The paper's method ranking is not reproduced; the four methods overlap within
  their intervals.

Evidence, environment, deviations and per-method tables are in
`results/20261107T040647Z_paper_protocol/` (run 2) and
`results/20261107T020153Z/` (run 1). Run 2 uses
`run_table_ii_paper_protocol.sh`, which wraps the upstream script with
`evaluate_paper_protocol.py`; `analyze_paper_protocol.py` and
`analyze_results.py` produce the breakdowns.

## Setup notes from the GPU run

The scripts above need these changes on an RTX 50-series GPU or a fresh
machine; they are not yet automated:

- Set `DITTO_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128`. The default
  cu121 build has no kernels for the RTX 5080.
- Install detectron2 with `pip install --no-build-isolation` after PyTorch.
- Install RAFT separately (`kwikwag/RAFT`, branch `feature/package`, `pip install
  -e . --no-deps`, then download `raft-things.pth`; use the Dropbox `?dl=1` form
  of the link) and `wandb`, `scikit-learn`, `ruamel.yaml`, `segment-anything`,
  `pytorch-lightning` (`--no-deps`), `lightning-utilities`, `torchmetrics`.
- CNOS builds SAM at import time, so the SAM `vit_h` weights must exist at
  `data/raw/ditto_upstream/data/sam_checkpoints/sam_vit_h_4b8939.pth`.
- The dataset archive extracts to `recordings_24_01_0*` folders; move them into
  `data/raw/ditto_upstream/demonstrations/`.
- The data server drops long connections and `curl -C -` restarts badly in WSL;
  a chunked ranged download (128 MB pieces) completed reliably.

| Issue | Work done | Remaining |
|---|---|---|
| `298-66` — Reproduce DITTO Table II on rigid objects | Setup, dataset, two full runs with environment and results saved | Resolve why means are about 2x the paper's (ask the authors which statistic and code version produced Table II) |

For future pushes, include `Refs 298-66` or the applicable issue ID in the
commit message. This supports Linear's GitHub commit linking when its webhook
is enabled. Use `Related to 298-46` when attaching literature-survey evidence
without changing that completed issue's status. A push alone does not establish
that an experiment has passed.
