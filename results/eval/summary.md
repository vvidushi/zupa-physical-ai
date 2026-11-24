# Evaluation results

1008 trials over 84 matched scenes (dev procedures).

## Success rate, unperturbed

| Model | L0 | L1 | L2 | L3 | All | Under perturbation |
|---|---|---|---|---|---|---|
| random | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0% (0/420) |
| scripted | 100% (21/21) | 100% (21/21) | 100% (21/21) | 100% (21/21) | 100% (84/84) | 35% (147/420) |

## Success rate under each perturbation

| Perturbation | random | scripted |
|---|---|---|
| cloth_displacement | 0% (0/84) | 1% (1/84) |
| fabric_bunching | 0% (0/84) | 50% (42/84) |
| grasp_slip | 0% (0/84) | 14% (12/84) |
| landmark_occlusion | 0% (0/84) | 60% (50/84) |
| partial_fold_reversal | 0% (0/84) | 50% (42/84) |

## Final state, unperturbed

| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |
|---|---|---|---|
| random | 0.363 | 45.0 | 50.0 |
| scripted | 1.000 | 0.0 | 50.9 |
