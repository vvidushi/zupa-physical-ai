# Evaluation results

252 trials over 84 matched scenes (dev procedures).

## Success rate, unperturbed

| Model | L0 | L1 | L2 | L3 | All | Under perturbation |
|---|---|---|---|---|---|---|
| ditto | 71% (15/21) | 76% (16/21) | 19% (4/21) | 29% (6/21) | 49% (41/84) | - |
| ditto_scale | 71% (15/21) | 76% (16/21) | 24% (5/21) | 33% (7/21) | 51% (43/84) | - |
| scripted | 76% (16/21) | 86% (18/21) | 81% (17/21) | 71% (15/21) | 79% (66/84) | - |

## Final state, unperturbed

| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |
|---|---|---|---|
| ditto | 0.834 | 3.3 | 51.8 |
| ditto_scale | 0.890 | 3.3 | 56.6 |
| scripted | 0.966 | 0.3 | 50.9 |
