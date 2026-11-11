# DITTO Table II reproduction, run 20261107T020153Z (298-66)

Status: **partial reproduction.** The pipeline runs end to end, but the means do
not match the paper. Do not report this as a match.

## Result, all 47 episodes, 3,652 comparisons per method

| Method (ours = paper) | Rot. ours | Rot. paper | Trans. ours | Trans. paper |
|---|---|---|---|---|
| `loftr_ransac` = LoFTR, no CNOS (**target**) | 0.4282 rad | 0.2226 rad | 0.0492 m | 0.0387 m |
| `cnos_loftr_ransac` = LoFTR + CNOS | 0.4148 | 0.2417 | 0.0583 | 0.0437 |
| `flow_ransac` = RAFT, no CNOS (assumed mapping) | 0.3901 | 0.2243 | 0.0514 | 0.0401 |
| `cnos_flow_ransac` = RAFT + CNOS (assumed mapping) | 0.3972 | 0.2288 | 0.0593 | 0.0441 |

Paper values are Table II of Heppert et al. 2024 (arXiv:2403.15203v2), checked
against the paper text on 2026-11-06. `dino_ransac` is not in the paper.

Observations (see `analysis.txt`):

- Every method is about 1.7-1.9x higher in rotation and 1.3x higher in
  translation, so the gap looks systematic and is not specific to LoFTR.
- Medians are close to the paper's means: LoFTR rotation median 0.208 rad,
  translation median 0.0277 m.
- 12.5% of LoFTR rotation errors exceed 1 rad. Without them the means are
  0.254 rad and 0.042 m.
- Worst tasks (LoFTR rotation mean): `pour_ttballs_cup_gray_bowl` 1.25 rad,
  `tennisball_cup_upright` 0.94 rad, `plugging_phone_charger` 0.62 rad.
- 71 "Ransac Failed! Returning identity matrix" lines in the run console. The
  log does not say which method each belongs to.
- 47 of 47 episodes completed; 0 exceptions in `evaluation.log`.

## Known differences from the paper (unresolved causes)

1. **Metric.** The script calls `eval_trajectories_3d` (closest-point distance
   to the other trajectory, both directions concatenated). The paper describes
   per-timestep Euclidean distance and axis-angle rotation, which is what
   `eval_trajectories_3d_old` computes. The upstream README mentions an updated
   metric. Closest-point translation cannot exceed the per-timestep value, so
   this alone does not explain the higher translation error. Not yet tested.
2. **Task split.** Upstream splits `tennisball_cup` into laying/upright; the
   paper merged them (upstream README, "Additions/Changes from the accepted
   paper"). About 5% of comparisons.
3. **Aggregation.** The paper does not say whether it averages per episode, per
   task or pooled, nor whether failures are excluded. Our mean is pooled over
   all comparisons, as in `ditto_baseline/summarize_results.py`.
4. **Versions.** PyTorch 2.11.0+cu128 (RTX 5080 needs CUDA 12.8; the setup
   script default is cu121), current kornia/LoFTR weights `indoor_new`.
5. **Data.** The script evaluated 47 runs: the curated `selected_episodes`
   list in upstream `config/valid_episodes.yaml`. The other 5 of the 52
   `config.yaml` files are `backup_episodes` (the sixth run of five tasks), so
   this is not a deviation. The `demonstrations/` folder was created by hand
   because the archive extracts without it.
6. **Manual installs** the setup script does not do: RAFT (kwikwag/RAFT,
   branch feature/package, `--no-deps`) with `raft-things.pth` from the
   Dropbox `dl=1` link, `wandb`, `scikit-learn`, `ruamel.yaml`,
   `segment-anything`, `pytorch-lightning` (`--no-deps`) plus
   `lightning-utilities` and `torchmetrics`, and the SAM `vit_h` weights to
   `data/sam_checkpoints/` (CNOS builds SAM at import time).

## Files

- `summary.json`: script output (LoFTR without CNOS only)
- `all_results.yaml`: raw per-comparison errors for all five methods. It has
  NumPy tags, so load it only with `yaml.UnsafeLoader` and only trust files you
  generated yourself.
- `analysis.txt`: output of `ditto_baseline/analyze_results.py`
- `evaluation.log`, `pip_freeze.txt`, `gpu.txt`, `python_version.txt`,
  `ditto_commit.txt` (upstream DITTO commit 46f9c71)
- Not copied: `console.log` (progress bars and warnings) and `single_runs/`
  (per-episode split of `all_results.yaml`).
