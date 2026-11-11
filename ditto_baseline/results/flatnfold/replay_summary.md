# Two-hand DITTO on Flat'n'Fold human demos (grid simulator, two grippers)

Own experiment, not comparable with the one-gripper five-way comparison. Target = the human's moves replayed with the true shirt placement; DITTO = the same moves with its own RANSAC yaw + translation estimate from landmarks; none = no alignment.

## Path error (Table-II style: transferred trajectory vs the true placement)

| Method | Level | rot mean (rad) | rot median | trans mean (m) | trans median | at grasps mean (m) |
|---|---|---|---|---|---|---|
| ditto | L0 | 0.0277 | 0.0201 | 0.0264 | 0.0249 | 0.0261 |
| ditto | L1 | 0.0277 | 0.0201 | 0.0264 | 0.0249 | 0.0261 |
| ditto | L2 | 0.0158 | 0.0033 | 0.0284 | 0.0274 | 0.0266 |
| ditto | L3 | 0.0617 | 0.0146 | 0.0472 | 0.0278 | 0.0377 |
| ditto | All | 0.0332 | 0.0153 | 0.0321 | 0.0268 | 0.0291 |
| none | L0 | 0.0140 | 0.0104 | 0.0105 | 0.0099 | 0.0098 |
| none | L1 | 0.1710 | 0.2055 | 0.0652 | 0.0643 | 0.0549 |
| none | L2 | 0.1873 | 0.2493 | 0.0699 | 0.0786 | 0.0512 |
| none | L3 | 0.1287 | 0.0967 | 0.0545 | 0.0503 | 0.0433 |
| none | All | 0.1253 | 0.0679 | 0.0500 | 0.0393 | 0.0398 |

## Fold success in the simulator (secondary)

Read with care: replaying the TRUE placement shifted by only 1-3 cm already fails (black_2, L0/L1: IoU 0.09-0.92, not monotonic in the shift), because the folded stack is small and 4-8 open-loop moves compound. The path error above is the stable number.

| Method | L0 | L1 | L2 | L3 | All |
|---|---|---|---|---|---|
| ditto | 6% (1/18) | 11% (2/18) | 0% (0/18) | 11% (2/18) | 7% (5/72) |
| none | 0% (0/18) | 0% (0/18) | 0% (0/18) | 0% (0/18) | 0% (0/72) |

## DITTO by take

| Take | human grasps | success | mean IoU | mean landmark err (cm) |
|---|---|---|---|---|
| black_2 | 6 | 8% (1/12) | 0.79 | 15.0 |
| green_1 | 6 | 0% (0/12) | 0.31 | 24.9 |
| grey_1 | 4 | 0% (0/12) | 0.56 | 15.7 |
| grey_2 | 4 | 0% (0/12) | 0.56 | 11.5 |
| greyad_1 | 5 | 8% (1/12) | 0.88 | 7.5 |
| greyad_2 | 7 | 25% (3/12) | 0.74 | 13.7 |
