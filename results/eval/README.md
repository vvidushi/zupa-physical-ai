# Evaluation results (298-79)

Every model is evaluated with the same runner, `zupa/eval/run.py`, so all five face the
identical scenes, demonstrations and fold targets, and their numbers sit in one table.

| File | What |
|---|---|
| `<model>/results.csv` | One row per trial: procedure, level, seed, perturbation, success, final mask IoU, landmark error, actions, time |
| `summary.md` | The side-by-side table over every model here (report section 4.4, model demo) |
| `summary.json` | The same numbers, plus `matched`: false when models were run on different trials |

`scripted` (the expert, an upper bound) and `random` (a lower bound) are the reference rows.

## Adding your model

1. In your model's `policy.py`, add a factory that loads your checkpoint and returns the policy:

   ```python
   def make_policy(seed: int) -> DemoConditionedACT:
       ...  # load weights from outside git (Drive / Hugging Face / HPC path)
       return DemoConditionedACT(encoder, head)
   ```

   The policy needs `name`, `reset(demo)` and `act(obs)` (see `zupa/models/base.py`).
   `reset` must not update any weights.

2. Run the standard evaluation, then rebuild the table:

   ```bash
   python -m zupa.eval.run --policy zupa.models.m1_act.policy:make_policy --combine
   ```

   Use the defaults (every dev procedure, L0-L3, the seeds and perturbations in
   `configs/experiment.yaml`) so your row is comparable. `--quick` (L0, seed 0, no
   perturbations) is for checking that your model runs, not for the table.

3. Commit `results/eval/<your model>/results.csv`, `summary.md` and `summary.json` in your PR.

If `summary.md` starts with a warning, some model was run with different options; re-run it
with the defaults.

## Scope

298A: dev procedures only; held-out procedures are refused. The held-out protocol, repeated
trials and bootstrap confidence intervals are 298B.
