# DITTO baseline through the shared harness (grid backend)

504 trials, 84 matched scenes. Record problems: 0.

DITTO here aligns the demo scene to the live scene from garment landmarks and replays the demonstrator's hand track. It is not the paper's LoFTR/RAFT pipeline.

## Success rate, unperturbed

| Procedure | L0 | L1 | L2 | L3 | All |
|---|---|---|---|---|---|
| fold_longsleeve_basic | 0% (0/3) | 0% (0/3) | 0% (0/3) | 0% (0/3) | 0% (0/12) |
| fold_napkin_triangle | 33% (1/3) | 33% (1/3) | 33% (1/3) | 100% (3/3) | 50% (6/12) |
| fold_pants_half | 0% (0/3) | 0% (0/3) | 100% (3/3) | 67% (2/3) | 42% (5/12) |
| fold_towel_half | 100% (3/3) | 100% (3/3) | 0% (0/3) | 67% (2/3) | 67% (8/12) |
| fold_towel_quarters | 0% (0/3) | 0% (0/3) | 0% (0/3) | 33% (1/3) | 8% (1/12) |
| fold_tshirt_basic | 0% (0/3) | 0% (0/3) | 0% (0/3) | 0% (0/3) | 0% (0/12) |
| fold_tshirt_sleeves_in | 0% (0/3) | 67% (2/3) | 33% (1/3) | 0% (0/3) | 25% (3/12) |
| **All** | 19% (4/21) | 29% (6/21) | 24% (5/21) | 38% (8/21) | 27% (23/84) |

## Mean final IoU and landmark error (unperturbed)

| Procedure | IoU | max landmark error (m) |
|---|---|---|
| fold_longsleeve_basic | 0.63 | 0.292 |
| fold_napkin_triangle | 0.84 | 0.064 |
| fold_pants_half | 0.88 | 0.161 |
| fold_towel_half | 0.90 | 0.042 |
| fold_towel_quarters | 0.74 | 0.092 |
| fold_tshirt_basic | 0.82 | 0.137 |
| fold_tshirt_sleeves_in | 0.90 | 0.087 |

## Success rate under perturbation

| Perturbation | Success |
|---|---|
| cloth_displacement | 0% (0/84) |
| fabric_bunching | 25% (21/84) |
| grasp_slip | 6% (5/84) |
| landmark_occlusion | 31% (26/84) |
| partial_fold_reversal | 24% (20/84) |
