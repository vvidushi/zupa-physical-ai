# ZUPA: Hardware Specs and Quote (298-78)

**Team 4 · DATA 298A · Prepared by Shreya Akotiya · 5 November 2026**

Hardware is **optional**. The core ZUPA comparison runs fully in simulation. This hardware supports the
small physical demonstration at the end of 298B (Workbook 1, §2.4).

**Plan: borrow from SJSU first, buy only if needed.** We are asking the department and lab what they already have.
Sections 1 and 2 say what we need, so equivalent equipment can be matched. The quote in section 3 is the
**fallback** if SJSU can't provide it.

## 0. Request to SJSU (any of these would work)

| We need | Acceptable from SJSU |
|---|---|
| 2 robot arms with grippers for two-handed folding | SO-100/SO-101 arms, or any small tabletop arm with a gripper and a Python or ROS interface |
| A way to teleoperate them (to record demonstrations) | Leader arms, or a teleoperation setup the lab already uses |
| 3 RGB-D cameras | Intel RealSense D415/D435/D455, or similar depth cameras |
| A table workspace of about 1 m × 1 m | Any lab bench with an emergency stop |

If SJSU provides all of this, the cost to the project is **$0**. If it provides only some of it, we buy only the
missing items from section 3.

## 1. What we need and why

| Item | Qty | Purpose |
|---|---|---|
| SO-ARM101 Pro kit (one leader + one follower arm, servo motors, no 3D-printed parts) | 2 | Two follower arms for two-handed folding. Two leader arms for two-handed teleoperation (LeRobot's bimanual setup pairs a left and a right leader with a left and a right follower) |
| SO-ARM101 3D-printed parts set | 2 | Arm frames. Only needed if SJSU's makerspace can't print them for free |
| Intel RealSense D435 RGB-D camera | 3 | Top, front and side views. These match the three cameras in our simulator (`cam_top`, `cam_front`, `cam_side`), so sim and real observations line up |
| Camera mounts, table clamps, powered USB 3 hub, cables | 1 set | Fixed camera positions, and enough power and bandwidth for 3 cameras and 4 arms |

**Note on quantity.** The earlier plan said "2 followers + 1 leader". The kit is sold as a leader + follower pair,
so 2 kits give 2 + 2. Bimanual teleoperation in LeRobot needs two leaders anyway.

## 2. Key specs

| Item | Specs |
|---|---|
| SO-ARM101 arm | 6 degrees of freedom including the gripper; serial bus servos with a USB controller board; supported directly by LeRobot (the same framework as our ACT model) |
| RealSense D435 | Stereo depth plus an RGB camera; USB-C; supported by `pyrealsense2`; indoor range of about 0.3–3 m, which covers a tabletop |
| Host computer | Any team laptop running Linux or macOS with USB 3 ports. Training stays on the GPU cluster or RunPod |

## 3. Fallback quote if we have to buy (estimated, November 2026)

| Item | Qty | Unit price | Total |
|---|---|---|---|
| SO-ARM101 Pro motor kit (leader + follower, no 3D-printed parts), Seeed Studio | 2 | $277.99 | $555.98 |
| SO-ARM101 3D-printed parts | 2 | $59.65 | $119.30 |
| Intel RealSense D435 (Intel store price) | 3 | $314.00 | $942.00 |
| Mounts, clamps, powered USB hub, cables (estimate) | 1 | about $100 | $100.00 |
| **Total before tax and shipping** | | | **$1,717.28** |

**Range:** about **$1,600–$2,000**.
- **Lower:** SJSU prints the arm parts for free, saving $119.
- **Upper:** the D435 sells at Amazon's $398 list price instead of $314, adding $252.

**Change from Workbook 1.** Workbook 1 estimated about $1,382. The difference comes from kit prices rising since
launch (the Pro kit was $240 in May 2025) and from adding mounts and a hub.

Prices are from public listings and change often. **Before purchase, get a written quote from Seeed Studio and
check the camera price with the university's preferred supplier.**

## 4. Before buying

1. **Wait for SJSU's answer (section 0).** Buy only what SJSU can't lend. Arms from the lab save about $675; cameras save about $942.
2. **Assembly time.** SO-101 needs physical assembly, motor setup and calibration. Plan about one week before any demo.
3. **Safety.** Set up an emergency stop and a clear workspace before powering the arms.
4. **Fallback.** If hardware isn't approved by early 298B, the project stays simulation-only. Nothing in the core comparison depends on it.

## Sources

- Seeed Studio SO-ARM101 kit: https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html
- SO-ARM101 kit pricing (RobotShop): https://www.robotshop.com/products/seeed-studio-so-arm101-ai-arm-servo-motor-kit-pro-lerobot-w-o-3d-printed-parts
- SO-ARM101 3D-printed parts: https://openelab.com/products/seeed-studio-so-arm101-kit
- Launch pricing (May 2025): https://www.cnx-software.com/2025/05/02/so-arm101-open-source-dual-robotic-arm-kit-works-with-hugging-faces-lerobot/
- Intel RealSense D435: https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435.html
- D435 price history (Amazon list price): https://camelcamelcamel.com/product/B07MWR2YJB
- LeRobot SO-101 setup: https://huggingface.co/docs/lerobot/main/en/so101
