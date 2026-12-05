# Evaluation results

84 trials over 42 matched scenes (dev procedures).

## Success rate, unperturbed

| Model | L0 | L1 | All | Under perturbation |
|---|---|---|---|---|
| ditto | 19% (4/21) | 0% (0/21) | 10% (4/42) | - |
| scripted | 76% (16/21) | 86% (18/21) | 81% (34/42) | - |

## Final state, unperturbed

| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |
|---|---|---|---|
| ditto | 0.667 | 14.4 | 50.8 |
| scripted | 0.964 | 0.7 | 50.8 |
