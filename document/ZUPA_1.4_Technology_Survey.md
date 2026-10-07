# 1.4 Technology and Solution Survey

**ZUPA — Zero-Update Procedure Acquisition** · Team 4 · DATA 298A
Owner: Zoheb Waghu · Draft 7 October 2026

---

## 1.4.1 Scope

This section surveys the **tools, products and frameworks** we could build the system *with* —
simulation engines, policy libraries, perception models, the vision-language model, and compute.
It is distinct from §1.5 (Literature Survey), which surveys the research *papers and their claims*
(DITTO, Diffusion Policy, ACT, and so on). Where a paper and a tool share a name, the tool is
assessed here on engineering grounds — licence, maturity, cost, and fit to our action space — and
the research contribution is assessed in §1.5.

The comparison axes are: **what it does / our use**, **licence**, **maturity**, **cost**, and
**fit to our action space** (the shared `Obs`/`Action` contract: end-effector delta pose plus
gripper, clipped to `MAX_D_POS` 0.05 m and `MAX_D_ROT` 0.15 rad per step).

## 1.4.2 Comparison

| Tool | Category | What it does / our use | Licence | Maturity | Cost | Fit — decision |
|---|---|---|---|---|---|---|
| **SoftGym** (NVIDIA FleX) | Simulation | Deformable-cloth simulation; our garment-folding environment and episode generator | SoftGym MIT; FleX SDK free, closed | Research-grade, actively used in cloth-manip papers | $0 (GPU time only) | Core action space is cloth; FleX models deformation. **Adopt — primary simulator.** |
| **LeRobot** (Hugging Face) | Policy library + hardware | ACT and diffusion policy backbones; SO-101 teleoperation and `LeRobotDataset` format | Apache 2.0 | Mature, large active community | $0 | Supplies Model 1 (ACT) and Model 2 (diffusion) backbones and the SO-101 interface; matches our delta-pose action space. **Adopt.** |
| **diffusers** (Hugging Face) | Generative modelling | Diffusion action head for Model 2 | Apache 2.0 | Mature, widely deployed | $0 | Reuse a maintained DDPM/DDIM rather than writing one; action head only, encoder frozen from Model 1. **Adopt — Model 2.** |
| **Qwen2.5-VL** (Alibaba) | Vision-language model | Demo video → ordered DSL subgoals for Model 3, fine-tuned with LoRA | Apache 2.0 | Current-generation VLM, active releases | $0 (open weights) | Strong video+text grounding; emits our DSL under LoRA. **Adopt — Model 3 emitter.** |
| **SAM** (Segment Anything, Meta) | Perception | Garment mask segmentation feeding the landmark stack | Apache 2.0 | Mature, de-facto standard | $0 | Produces the cloth masks the `Obs` schema requires. **Adopt — perception.** |
| **RunPod** | Cloud compute | On-demand GPU overflow for peak/large-VRAM jobs | Commercial (pay-as-you-go) | Mature managed service | A100 80 GB $1.19–1.59/hr | University cluster is primary; cloud absorbs deadline peaks (diffusion, MPC). **Adopt — as needed.** See §2.4. |
| **Isaac Sim / GarmentLab** (NVIDIA) | Simulation | Photoreal GPU simulation with garment assets | NVIDIA licence, free | Powerful but heavyweight | $0 (GPU time only) | Setup and compute cost exceed the 298A benefit; SoftGym already covers the testbed. **Reject for 298A** (revisit in 298B if photorealism is needed). |
| **ROS / MoveIt** | Middleware / planning | Robot middleware and motion planning | BSD / Apache 2.0 | Mature, industry standard | $0 | Our pipeline is simulation-first and drives SO-101 through LeRobot; ROS adds integration overhead without a 298A payoff. **Reject for 298A.** |

## 1.4.3 Selection rationale

The stack is chosen to hold the experimental contract fixed while varying only architecture:

- **Simulation — SoftGym over Isaac Sim/GarmentLab.** The claim is tested on deformable cloth,
  which FleX simulates directly; SoftGym is already stood up (PyFlex Docker container, 09/22
  minutes). Isaac Sim/GarmentLab would add photorealism we do not need in 298A at a real setup and
  GPU cost, so it is explicitly deferred.
- **Policies — LeRobot + diffusers.** Both Model 1 (ACT) and Model 2 (diffusion) reuse maintained
  implementations so the only thing that differs between them is the action head — Model 2 reuses
  Model 1's encoder verbatim. Writing either from scratch would risk introducing an implementation
  difference that invalidates the comparison.
- **Reasoning — Qwen2.5-VL + LoRA.** The hierarchical model needs a VLM that grounds a video
  demonstration into language-like subgoals; Qwen2.5-VL is open-weight and fine-tunes cheaply with
  LoRA on our BiFold-derived DSL pairs.
- **Perception — SAM.** Open, mature, and sufficient to produce the masks the `Obs` schema needs.
- **Compute — university cluster, RunPod for overflow.** The cluster is the free primary; RunPod
  covers the diffusion/MPC peaks that the revised GPU-hour budget exposes (see §2.4).
- **Rejected for 298A — ROS/MoveIt and Isaac Sim/GarmentLab**, on cost-to-benefit grounds rather
  than capability. Both remain options for a 298B hardware or photorealism extension.

All adopted software is open-source (Apache 2.0 / MIT), so the software line of the budget is
\$0; the only paid resources are optional hardware and cloud-GPU overflow, costed in §2.4.

---

## Sources

Pricing figures referenced here are detailed with retrieval dates in §2.4 (Resource Plan).
Licences are the projects' stated licences as of 7 October 2026.
