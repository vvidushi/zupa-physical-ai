# Step 5c: why DITTO scores 0% with human demos

## Part 1: what each demo folds (grasps after the shake-out, in its own shirt's body frame)

| Demo | Grasps, in order | Body fold |
|---|---|---|
| simulator demo (the target's fold) | side_in_L, side_in_R, half_down(L+R) | half_down(L+R) |
| 0033 | other, tiny, side_in_L, side_in_R, half_up(L+R), sideways(L+R) | half_up(L+R), sideways(L+R) |
| 0041 | other, tiny, side_in_L, side_in_R, half_up(L+R), sideways(L+R) | half_up(L+R), sideways(L+R) |
| 0046 | off_shirt, other, half_up(L+R), off_shirt(L+R), sideways(L+R) | half_up(L+R), sideways(L+R) |
| 0047 | other, off_shirt, half_up(L+R), off_shirt(L+R), sideways(L+R) | half_up(L+R), sideways(L+R) |
| 0062 | side_in_R, side_in_L, half_up(L+R), side_in_L | half_up(L+R) |
| 0146 | other, half_up(L+R), half_down(L+R), sideways(L+R) | half_up(L+R), half_down(L+R), sideways(L+R) |
| 0147 | other, other, half_up(L+R), half_down(L+R), tiny(L+R) | half_up(L+R), half_down(L+R) |

## Part 2: where each trial ends up (fold_tshirt_basic, L0, seeds 0-2; values are the mean over the 3 seeds)

Target (the simulator script's fold): garment area 0.34 of the flat shirt, centred at 0.86 along the shirt (0 = collar end, 1 = hem end). Success needs IoU >= 0.75 and every landmark within 3 cm.

| Model | Demo | Success | IoU | Max landmark err (cm) | Garment area (flat = 1) | Centre along shirt | Grasps that caught cloth | Fit error median / max (cm) |
|---|---|---|---|---|---|---|---|---|
| do nothing | - | 0/3 | 0.25 | 52 | 1.00 | 0.38 | - | - |
| scripted | sim | 1/3 | 0.89 | 6 | 0.36 | 0.87 | 12/12 | - |
| ditto | sim | 1/3 | 0.89 | 6 | 0.36 | 0.87 | 12/12 | - |
| ditto | 0033 | 0/3 | 0.00 | 52 | 0.30 | 0.16 | 15/24 | 4.9 / 14.2 |
| ditto_affine | 0033 | 0/3 | 0.00 | 52 | 0.35 | 0.18 | 12/24 | 1.9 / 5.7 |
| ditto | 0041 | 0/3 | 0.08 | 47 | 0.37 | 0.42 | 9/24 | 5.6 / 11.4 |
| ditto_affine | 0041 | 0/3 | 0.09 | 46 | 0.56 | 0.38 | 6/24 | 2.4 / 5.5 |
| ditto | 0046 | 0/3 | 0.00 | 58 | 0.38 | 0.18 | 9/24 | 4.5 / 20.4 |
| ditto_affine | 0046 | 0/3 | 0.00 | 52 | 0.36 | 0.07 | 7/24 | 1.5 / 3.3 |
| ditto | 0047 | 0/3 | 0.10 | 50 | 0.72 | 0.32 | 6/24 | 6.2 / 15.7 |
| ditto_affine | 0047 | 0/3 | 0.13 | 50 | 0.73 | 0.35 | 6/24 | 4.2 / 8.6 |
| ditto | 0062 | 0/3 | 0.20 | 50 | 0.64 | 0.38 | 6/15 | 6.6 / 11.0 |
| ditto_affine | 0062 | 0/3 | 0.13 | 48 | 0.54 | 0.34 | 9/15 | 3.0 / 6.7 |
| ditto | 0146 | 0/3 | 0.08 | 34 | 0.22 | 0.58 | 14/21 | 12.3 / 20.8 |
| ditto_affine | 0146 | 0/3 | 0.10 | 41 | 0.30 | 0.57 | 12/21 | 5.8 / 9.1 |
| ditto | 0147 | 0/3 | 0.02 | 50 | 0.52 | 0.27 | 15/24 | 6.8 / 27.1 |
| ditto_affine | 0147 | 0/3 | 0.00 | 41 | 0.51 | 0.34 | 12/24 | 3.9 / 7.5 |
