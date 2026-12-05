# Step 5: DITTO from human demos

192 trials, fold_tshirt_basic, L0-L3 x seeds 0-2, 7 clean human demos (0033, 0041, 0046, 0047, 0062, 0146, 0147), load_demo(frame='sim'), human-hands-v3. 22 min.

## Success rate, unperturbed

| Model | Demo | L0 | L1 | L2 | L3 | All | Mean IoU | Median landmark err (cm) |
|---|---|---|---|---|---|---|---|---|
| ditto | human x7 | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0.063 | 50.6 |
| ditto_scale | human x7 | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0.102 | 51.9 |
| ditto_simdemo | simulator | 33% (1/3) | 33% (1/3) | 0% (0/3) | 0% (0/3) | 17% (2/12) | 0.779 | 7.3 |
| scripted | simulator | 33% (1/3) | 67% (2/3) | 0% (0/3) | 33% (1/3) | 33% (4/12) | 0.866 | 5.9 |

## Official ditto, per human demo (12 scenes each)

| Demo | Success | Mean IoU | Shake-out points skipped | Points left | Points kept | Thinning tol (cm) | Actions used |
|---|---|---|---|---|---|---|---|
| 0033 | 0% (0/12) | 0.000 | 67 | 188 | 114 | 0.5 | 170 |
| 0041 | 0% (0/12) | 0.094 | 64 | 195 | 125 | 0.5 | 191 |
| 0046 | 0% (0/12) | 0.002 | 72 | 159 | 136 | 0.2 | 190 |
| 0047 | 0% (0/12) | 0.113 | 66 | 192 | 117 | 0.5 | 170 |
| 0062 | 0% (0/12) | 0.126 | 85 | 137 | 137 | 0.0 | 166 |
| 0146 | 0% (0/12) | 0.076 | 82 | 147 | 147 | 0.0 | 164 |
| 0147 | 0% (0/12) | 0.029 | 79 | 166 | 166 | 0.0 | 184 |
