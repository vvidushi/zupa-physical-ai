# Vidushi — Workbook 2 ACT evidence

For the team workbook due November 11, 2026. The 298-83 tiny-set check is the
SoftGym LeRobot ACT run in `runpod/runpod_20261105_033057/`.

## Memorization result

- 10 development episodes, 260 steps, two procedures, five seeds each.
- Normalized masked action L1: **0.4379** initially; best **0.000978** at epoch 788. Threshold 0.001. Passed.
- Encoder unchanged. Reloaded checkpoint matches. Independent laptop reload matches.
- [Loss curve](runpod/runpod_20261105_033057/loss.png) · [Loss data](runpod/runpod_20261105_033057/loss.csv) · [Metrics](runpod/runpod_20261105_033057/results.json)
- Episodes: [act_tiny_softgym](runpod/act_tiny_softgym/) · Notebook: [train_m1_tiny.ipynb](train_m1_tiny.ipynb)

This supports rubric **4.2** and **4.4**, and the ACT part of **4.1/4.3**. It is teacher-forced memorization on 10 episodes. Rollout success and human-demo transfer are the separate 298-84 evidence.
