# Step 5: DITTO from human demos

192 trials, fold_tshirt_basic, L0-L3 x seeds 0-2, 7 clean human demos (0033, 0041, 0046, 0047, 0062, 0146, 0147), load_demo(frame='sim'), human-hands-v3. 27 min.

## Success rate, unperturbed

| Model | Demo | L0 | L1 | L2 | L3 | All | Mean IoU | Median landmark err (cm) |
|---|---|---|---|---|---|---|---|---|
| ditto | human x7 | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0.014 | inf |
| ditto_scale | human x7 | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/21) | 0% (0/84) | 0.044 | inf |
| ditto_simdemo | simulator | 33% (1/3) | 33% (1/3) | 0% (0/3) | 0% (0/3) | 17% (2/12) | 0.779 | 7.3 |
| scripted | simulator | 33% (1/3) | 67% (2/3) | 0% (0/3) | 33% (1/3) | 33% (4/12) | 0.866 | 5.9 |

## Official ditto, per human demo (12 scenes each)

| Demo | Success | Mean IoU | Points in track | Points kept | Thinning tol (cm) | Actions used |
|---|---|---|---|---|---|---|
| 0033 | 0% (0/12) | 0.009 | 255 | 65 | 2.0 | 199 |
| 0041 | 0% (0/12) | 0.001 | 259 | 47 | 5.0 | 200 |
| 0046 | 0% (0/12) | 0.030 | 231 | 56 | 3.0 | 196 |
| 0047 | 0% (0/12) | 0.004 | 258 | 52 | 3.0 | 188 |
| 0062 | 0% (0/12) | 0.001 | 222 | 98 | 1.0 | 191 |
| 0146 | 0% (0/12) | 0.051 | 229 | 121 | 0.5 | 188 |
| 0147 | 0% (0/12) | 0.003 | 245 | 98 | 1.0 | 183 |
