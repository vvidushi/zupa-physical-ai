# Evaluation results

1008 trials over 84 matched scenes (dev procedures).

## Success rate, unperturbed

| Model | L0 | L1 | L2 | L3 | All | Under perturbation |
|---|---|---|---|---|---|---|
| ditto | 71% (15/21) | 76% (16/21) | 19% (4/21) | 29% (6/21) | 49% (41/84) | 26% (108/420) |
| scripted | 76% (16/21) | 86% (18/21) | 81% (17/21) | 71% (15/21) | 79% (66/84) | 34% (143/420) |

## Success rate under each perturbation

| Perturbation | ditto | scripted |
|---|---|---|
| cloth_displacement | 1% (1/84) | 1% (1/84) |
| fabric_bunching | 36% (30/84) | 54% (45/84) |
| grasp_slip | 8% (7/84) | 10% (8/84) |
| landmark_occlusion | 40% (34/84) | 60% (50/84) |
| partial_fold_reversal | 43% (36/84) | 46% (39/84) |

## Final state, unperturbed

| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |
|---|---|---|---|
| ditto | 0.834 | 3.3 | 51.8 |
| scripted | 0.966 | 0.3 | 50.9 |
