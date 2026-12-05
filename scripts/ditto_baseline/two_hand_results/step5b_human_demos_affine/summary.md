# Step 5: DITTO from human demos

96 trials, fold_tshirt_basic, L0-L3 x seeds 0-2, 7 clean human demos (0033, 0041, 0046, 0047, 0062, 0146, 0147), load_demo(frame='sim'), human-hands-v3. 12 min.

## Success rate, unperturbed

| Model | Demo | L0 | L1 | L2 | L3 | All | Mean IoU | Median landmark err (cm) |
|---|---|---|---|---|---|---|---|---|
| ditto_affine | human x7 | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0.066 | 47.8 |
| ditto_affine_simdemo | simulator | 33% (1/3) | 33% (1/3) | 0% (0/3) | 33% (1/3) | 25% (3/12) | 0.816 | 7.7 |

## ditto_affine (extra), per human demo (12 scenes each)

| Demo | Success | Mean IoU | Shake-out points skipped | Points left | Points kept | Thinning tol (cm) | Actions used |
|---|---|---|---|---|---|---|---|
| 0033 | 0% (0/12) | 0.000 | 67 | 188 | 119 | 0.5 | 190 |
| 0041 | 0% (0/12) | 0.089 | 64 | 195 | 89 | 1.0 | 184 |
| 0046 | 0% (0/12) | 0.000 | 72 | 159 | 114 | 0.5 | 186 |
| 0047 | 0% (0/12) | 0.124 | 66 | 192 | 122 | 0.5 | 195 |
| 0062 | 0% (0/12) | 0.139 | 85 | 137 | 137 | 0.0 | 173 |
| 0146 | 0% (0/12) | 0.108 | 82 | 147 | 147 | 0.0 | 169 |
| 0147 | 0% (0/12) | 0.003 | 79 | 166 | 166 | 0.0 | 192 |
