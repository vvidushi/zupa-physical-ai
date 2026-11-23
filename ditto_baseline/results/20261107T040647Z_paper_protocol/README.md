# DITTO Table II, paper protocol, run 20261107T040647Z (298-66)

Status: **partial reproduction.** The pipeline runs end to end under the paper's
described protocol. Our *medians* agree with Table II within sampling
uncertainty; our *means*, which is what the authors' own notebook reports, are
about 2x the paper's. Why is unresolved. Do not report this as an exact match.

Run: `ditto_baseline/run_table_ii_paper_protocol.sh`, 2026-11-06 20:07 to 21:46
local, 1 h 39 min, RTX 5080, 47 of 47 episodes, 0 exceptions, 178 comparisons
per method. 81 "Ransac Failed! Returning identity matrix" lines in the console
(run 1 had 71); the log does not say which method each belongs to. Upstream DITTO
commit 46f9c71 (`ditto_commit.txt`).

## Protocol (differences from upstream defaults, via `evaluate_paper_protocol.py`)

- Metric: the paper's per-timestep Euclidean distance and axis-angle rotation
  (`eval_trajectories_3d_old`). Upstream's script now uses a closest-point,
  two-direction metric; that value is stored alongside as `new_*` in `pairs.jsonl`.
- `tennisball_cup_laying` and `tennisball_cup_upright` merged into one task of 5
  episodes, as in the paper (upstream README, "Additions/Changes from the
  accepted paper").

## Result (paper metric; paper = Table II, Heppert et al. 2024, arXiv:2403.15203v2)

| Method | Mean rot. | Median rot. | Paper rot. | Mean trans. | Median trans. | Paper trans. |
|---|---|---|---|---|---|---|
| LoFTR, no CNOS (**target**) | 0.4685 | 0.2496 | 0.2226 | 0.0871 | 0.0472 | 0.0387 |
| LoFTR + CNOS | 0.4890 | 0.2452 | 0.2417 | 0.0976 | 0.0452 | 0.0437 |
| RAFT, no CNOS (assumed = `flow_ransac`) | 0.4447 | 0.2242 | 0.2243 | 0.0949 | 0.0402 | 0.0401 |
| RAFT + CNOS (assumed = `cnos_flow_ransac`) | 0.4460 | 0.2331 | 0.2288 | 0.0992 | 0.0411 | 0.0441 |

Run 1 (upstream default metric, `../20261107T020153Z/`) gave means of 0.428 rad /
0.0492 m for the target method.

## What can and cannot be concluded

- Pooled medians under the paper's metric fall inside our 95% bootstrap interval
  for 7 of 8 paper values. The exception is LoFTR translation (ours 0.047,
  interval 0.041-0.055, paper 0.039).
- The authors' notebook (`notebooks/eval/poses.ipynb`) prints a pooled **mean**,
  not a median, and the paper does not state which statistic Table II uses. The
  median agreement is therefore a hypothesis. It was found after comparing six
  aggregations under two metrics, so it is exploratory.
- All four of our means are 1.9-2.2x (rotation) and 2.2-2.4x (translation) the
  paper's, so the gap is shared by every method. It is driven by a heavy tail:
  about 13% of LoFTR timesteps have rotation error above 1 rad, and
  `pour_ttballs_cup_gray_bowl` averages 1.24 rad.
- The paper's method ranking is not reproduced (the paper has LoFTR best; our
  medians have it slightly worst), but the four medians overlap within their
  intervals, so the data cannot separate them.
- The translation gap does not come from the metric choice: the paper's metric
  gives a *higher* translation error than upstream's closest-point metric.
- Other differences: PyTorch 2.11.0+cu128 (RTX 5080) instead of CUDA 12.1;
  `demonstrations/` created by hand; RAFT, SAM `vit_h` weights and extra
  packages installed manually (see `../20261107T020153Z/README.md`).

## Possible next step

Ask the authors (upstream issue tracker) which statistic and code version
produced Table II. The upstream README says the metric was updated after the
paper and that updated results will be released.

## Files

- `summary.json`: script output (mean, LoFTR no CNOS)
- `pairs.jsonl`: per-comparison errors under both metrics, five methods
- `all_results.yaml`: upstream-format results (paper metric); NumPy-tagged YAML,
  load only with `yaml.UnsafeLoader` and only if you generated it
- `analysis.txt`: output of `ditto_baseline/analyze_paper_protocol.py`
- `evaluation.log`, `pip_freeze.txt`, `gpu.txt`, `python_version.txt`, `ditto_commit.txt`
- Not copied: `console.log`, `single_runs/`
