# 2.4 Resource Plan and Costs

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · Draft 7 October 2026

---

## 2.4.1 Summary

The core five-condition comparison **completes in simulation** on the university GPU cluster, so
the project is deliverable at **near-zero marginal cost**: all software is open-source, and
primary compute is the cluster. Two cost lines are real: **cloud-GPU overflow** for deadline
peaks and large-VRAM jobs (~\$320), and the **optional physical-robot path** (~\$1,590) that is
contingent on the Phase 0 hardware go/no-go. All figures below are live vendor prices with the
retrieval date stated; none are estimated.

## 2.4.2 Cost table

| Category | Item | Spec | Unit cost (retrieved) | Qty | Line total | Justification |
|---|---|---|---|---|---|---|
| Hardware | SO-ARM101 kit | 1 leader + 1 follower, servo kit (w/o 3D parts), Seeed Studio | \$220 (7 Oct 2026) | 2 | \$440 | Bimanual folding needs 2 followers; 1 kit's leader drives teleoperation, the second is a spare |
| Hardware | 3D-printed arm parts | Printed in-house on dept. printer | \$0 (filament ~\$35 if outsourced) | 3 | \$0 | Kits ship without 3D parts; printed locally |
| Hardware | RGB-D camera | Intel RealSense D435 | \$314 (7 Oct 2026) | 3 | \$942 | Three views mitigate self-occlusion, the dominant perception failure |
| Hardware | Portable SSD | Samsung T7 1 TB (USB 3.2) | \$209 (5 Oct 2026) | 1 | \$209 | Local, durable backup of raw + processed data |
| **Hardware subtotal** | | | | | **\$1,591** | *Contingent on hardware go/no-go; sim-only path is \$0* |
| Compute | University cluster GPU | 24 GB VRAM | \$0 | — | \$0 | Primary training and evaluation |
| Compute | Cloud GPU overflow | RunPod A100 80 GB (Secure Cloud) | \$1.59/hr (7 Oct 2026) | ~200 hr | ~\$318 | Deadline peaks + diffusion/MPC jobs exceeding 24 GB VRAM |
| Storage | Working datasets | ~200 GB (VR-Folding ~80 GB + episodes + checkpoints) | \$0 (cluster/NAS) | — | \$0 | University storage; RunPod charges no ingress/egress |
| Software | PyTorch, SoftGym, LeRobot, diffusers, SAM, Qwen2.5-VL | Open-source | \$0 | — | \$0 | Licences listed in §2.4.4 |
| **Total (sim-first)** | | | | | **~\$320** | Cloud overflow only |
| **Total (with hardware)** | | | | | **~\$1,911** | If the hardware path is approved |

Cloud alternative for reference: Lambda A100 40 GB is \$1.99/hr and A100 80 GB SXM \$2.79/hr
(7 Oct 2026); RunPod Community Cloud A100 is \$1.19/hr. RunPod Secure at \$1.59/hr is the planning
rate for reliability during deadline windows.

## 2.4.3 Compute re-budget

The original **400 GPU-hour** estimate predates Model 2 (diffusion) and Model 4 (world model +
MPC). Diffusion heads take many more sampling steps than ACT, and MPC scores *K* candidate
rollouts per control step at evaluation time across roughly 600–1,500 episodes. The revised
estimate is **~800 GPU-hours**:

| Workload | Est. GPU-hours |
|---|---|
| Perception (SAM fine-tune + landmark detector) | ~60 |
| SoftGym episode generation (~2,500 episodes) | ~80 |
| DITTO baseline (LoFTR/RAFT) | ~40 |
| Model 1 — ACT | ~80 |
| Model 2 — Diffusion (extra sampling steps) | ~180 |
| Model 3 — Qwen2.5-VL LoRA | ~60 |
| Model 4 — world model + MPC (K-rollout eval) | ~250 |
| Evaluation sweeps (5 conditions × L0–L3 + perturbations, matched trials) | ~50 |
| **Total** | **~800** |

**How the gap is closed.** The university cluster carries the bulk at \$0. Cloud overflow is
budgeted at **~200 hours** on RunPod A100 (~\$318) for two situations the cluster cannot absorb:
deadline-driven peaks where jobs queue, and the diffusion/MPC jobs that need >24 GB VRAM. At
\$1.59/hr this is a hard cap; Community Cloud (\$1.19/hr) lowers it further if reliability allows.

## 2.4.4 Software licences

| Software | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| SoftGym | MIT (FleX SDK free, closed-source) |
| LeRobot | Apache 2.0 |
| diffusers | Apache 2.0 |
| Segment Anything (SAM) | Apache 2.0 |
| Qwen2.5-VL | Apache 2.0 |

All adopted software is open-source and free for research use; the software budget is \$0.

---

## Sources (retrieved 7 October 2026 unless noted)

- SO-ARM101 kit — Seeed Studio: <https://www.seeedstudio.com/SO-101-Low-Cost-AI-Arm-Kit-Pro-p-6427.html> (kit from \$220)
- Intel RealSense D435 — Intel RealSense Store: <https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435.html> (\$314; D435i \$334)
- Samsung T7 1 TB SSD — Walmart listing \$209 (retrieved 5 Oct 2026): <https://www.samsung.com/us/memory-storage/portable-ssd/portable-ssd-t7-usb-3-2-1tb-blue-sku-mu-pc1t0h-am/>
- RunPod GPU pricing — <https://www.runpod.io/pricing> (A100 80 GB Secure \$1.59/hr, Community \$1.19/hr)
- Lambda GPU pricing — <https://lambda.ai/service/gpu-cloud> (A100 40 GB \$1.99/hr, A100 80 GB SXM \$2.79/hr)
