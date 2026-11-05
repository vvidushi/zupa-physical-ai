# Model 1 tiny-set result (298-83)

Linear issue: [298-83](https://linear.app/298a-team-4-zupa-physical-ai/issue/298-83/overfit-a-tiny-dataset-to-prove-act-training-works).

Completed RunPod run on 10 SoftGym development episodes. LeRobot 0.6.1 ACT,
frozen shared ResNet18 features, CUDA. This is teacher-forced memorization of
those 10 episodes. It is not a rollout-success or human-video result.

## Result

`wrk_2/runpod/runpod_20261105_033057/`

- Data: `wrk_2/runpod/act_tiny_softgym/` — 5 seeds each of `fold_napkin_triangle` and `fold_towel_half`, 260 steps.
- Normalized masked action L1: **0.4379** initially, **0.000978** at epoch 788. Threshold 0.001. Memorization passed.
- Checkpoint reload matches. An independent laptop CPU reload matched the saved loss.
- Loss curve: `loss.png` and `loss.csv`. Metrics: `results.json`.
- Notebook with the saved outputs: `wrk_2/train_m1_tiny.ipynb`.
