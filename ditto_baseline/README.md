# DITTO baseline reproduction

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

This folder covers `298-66`, due October 31, 2026. The setup and evaluation
scripts are prepared; the GPU run and measured reproduction results are pending.

| Issue | Work prepared | Remaining evidence |
|---|---|---|
| `298-66` — Reproduce DITTO Table II on rigid objects | Setup, dataset download, evaluation, and summary scripts | Run on the GPU with the official dataset; save errors, environment, and deviations |

For future pushes, include `Refs 298-66` or the applicable issue ID in the
commit message. This supports Linear's GitHub commit linking when its webhook
is enabled. Use `Related to 298-46` when attaching literature-survey evidence
without changing that completed issue's status. A push alone does not establish
that an experiment has passed.
