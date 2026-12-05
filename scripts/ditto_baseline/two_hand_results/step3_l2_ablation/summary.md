# Evaluation results

210 trials over 105 matched scenes (dev procedures).

## Success rate, unperturbed

| Model | L2 | L2-move_only | L2-no_size | L2-no_stiffness | L2-no_wrinkles | All | Under perturbation |
|---|---|---|---|---|---|---|---|
| ditto | 19% (4/21) | 62% (13/21) | 43% (9/21) | 5% (1/21) | 5% (1/21) | 27% (28/105) | - |
| scripted | 81% (17/21) | 67% (14/21) | 81% (17/21) | 76% (16/21) | 71% (15/21) | 75% (79/105) | - |

## Final state, unperturbed

| Model | Mean mask IoU | Median landmark error (cm) | Mean actions |
|---|---|---|---|
| ditto | 0.769 | 4.8 | 52.7 |
| scripted | 0.966 | 0.0 | 50.9 |
