# Literature Survey: Simulation and Evaluation (2025–2026)

**ZUPA: Zero-Update Procedure Acquisition** · Team 4 · DATA 298A/298B

Shreya Akotiya · Compiled 21 October 2026 · Linear 298-75 · Annotated bibliography with integration notes

---

## Scope and method

This section covers the two parts of ZUPA that every model's results depend on: the **garment
simulator** (`zupa/envs/`) and the **evaluation harness and success function** (`zupa/eval/`). The
existing §1.5 survey and the 2025–2026 supplement focus on policy families. Neither covers how cloth
is simulated or how folding success is measured and compared, which is where this section fits.

Only work published in **2025–2026** is included. Papers already cited in the supplement (RoboFolDeX,
FoldNet++, DexGarmentLab, SimWeaver) are not repeated. Every entry was existence-checked through
literature search, and its authors, venue and headline result were confirmed against the arXiv
record or the publisher's page. Numbering uses an **E-prefix** so it does not collide with the main
reference list or the supplement's S-prefix.

---

## A · Simulation fidelity (informs the simulator backends)

[E1] W. Hu, X. Tang, Y. E, Y. Li, Z. Shu, W. Li, H. Wang, and R. Yang, "Real Garment Benchmark
(RGBench): A Comprehensive Benchmark for Robotic Garment Manipulation featuring a High-Fidelity
Scalable Simulator," in *Proc. AAAI Conf. Artificial Intelligence*, vol. 40, pp. 18306–18314, 2026.
arXiv:2511.06434. *(authors/venue verified)*
**Contribution:** a garment benchmark with more than 6,000 garment meshes, a new cloth simulator,
and a protocol that scores simulation quality against carefully measured real garment dynamics. The
authors report about 20% lower simulation error than existing cloth simulators while running about
three times faster. An evaluation subset of nine real garments with ground-truth point clouds is
released for testing any simulator's sim-to-real gap.
**Integration into ZUPA:** gives us a way to **measure, not assume,** how realistic our simulator is.
The nine-garment subset can score both of our backends (`GridClothSim` and `SoftGymClothSim`) on
the same footing. Its mesh set is a route to the non-rectangular garments that the SoftGym backend
cannot yet load (t-shirt, long-sleeve, pants).

[E2] Y. Ru, L. Zhuang, Z. He, F. P. Audonnet, and G. Aragon-Camarasa, "Can Real-to-Sim Approaches
Capture Dynamic Fabric Behavior for Robotic Fabric Manipulation?," in *Proc. IEEE/RSJ Int. Conf.
Intelligent Robots and Systems (IROS)*, 2025, pp. 8926–8933. arXiv:2503.16310. *(authors/venue verified)*
**Contribution:** evaluates real-to-sim methods that estimate fabric physical parameters from
real observations, and proposes a physics-informed neural network for it. The method works well for
quasi-static motion but has limits on dynamic motion.
**Integration into ZUPA:** our folds are **quasi-static** pick-and-place moves, which is the regime
where real-to-sim estimation is reported to work. That supports tuning the SoftGym cloth stiffness
from real fabric rather than using defaults. It also warns against dynamic actions (flings) if we
later want to claim sim-to-real fidelity. The L2 level varies stiffness by ±30%; this line of work
is how that range should be justified.

[E3] A. Nayak, F. Coltraro, M. Alberich-Carramiñana, and C. Torras, "A Simple Gripper Interface for
Simulator-Agnostic Cloth Manipulation," arXiv:2609.29340, 2026. *(authors verified)*
**Contribution:** a kinematic gripper model for cloth. The gripper is a pose, a jaw state and an
attached grasping volume (a box for pinch grasps, a pyramid for point grasps). On closing, the cloth
points inside the volume are stored in the gripper frame and move with it, then are squeezed toward
the grasp centre. It needs only cloth positions and a way to impose target positions, so it works in
any simulator. The authors validate it in a constraint-based cloth simulator and replay the same
trajectory on a real arm.
**Integration into ZUPA:** this is very close to the design already in `zupa/envs/`. Our grid
backend grasps every particle within a radius of the gripper tip and moves them rigidly with it, and
the same `ClothSim` interface wraps SoftGym. The paper is a citable precedent for that
**simulator-agnostic interface**. Its box-shaped pinch volume and squeeze step are concrete
improvements to try, because our current single-point pinch makes edge folds loose (the corners
droop).

---

## B · Measuring success and comparing policies (informs the harness and the success function)

[E4] A. Badithela, D. Snyder, L. Zha, J. Mikhail, M. O'Kelly, A. Dixit, and A. Majumdar, "Reliable
and Scalable Robot Policy Evaluation with Imperfect Simulators," arXiv:2510.04354, 2025.
*(authors verified)*
**Contribution:** SureSim combines large-scale simulation with a small set of real-world trials.
Treating it as prediction-powered inference, it uses paired real and simulated runs to correct the
simulator's bias, and gives confidence intervals on a policy's real-world performance. Tested on
Diffusion Policy and a fine-tuned π0, it saves 20–25% of hardware evaluation effort for similar
bounds.
**Integration into ZUPA:** ZUPA is simulation-first with an optional SO-101 hardware demo, so this is
the right statistical frame for connecting the two. Because our harness makes `(procedure, level,
seed)` fully determine a scene, each real trial can be **paired** with its simulated twin, which is
exactly what the method needs. It turns "the sim isn't perfect" from a threat to validity into a
quantified correction.

[E5] D. Snyder, A. Badithela, N. Matni, G. Pappas, A. Majumdar, M. Itkina, and H. Nishimura, "Beyond
Binary Success: Sample-Efficient and Statistically Rigorous Robot Policy Comparison," in *Proc.
Robotics: Science and Systems (RSS) XXII*, 2026. arXiv:2603.13616. *(authors/venue verified)*
**Contribution:** a sequential test, based on safe anytime-valid inference, for deciding which of two
policies is better, stopping as soon as the evidence is enough at a chosen confidence level. Unlike
earlier methods it handles partial-credit progress and continuous metrics, not just pass/fail. It
reports up to 70% less evaluation effort than standard batch testing and up to 50% less than
sequential tests limited to binary outcomes. Policies separate faster on fine-grained progress than
on binary success.
**Integration into ZUPA:** our current plan is 10 trials per condition with a paired bootstrap
(`configs/experiment.yaml`) and a **binary** `success()` (mask IoU ≥ τ and landmark error ≤ ε). The
harness already records the continuous values (`final_iou`, `landmark_error`) in every
`TrialRecord`. This paper argues for comparing models on those values directly. That could make the
5-model × L0–L3 comparison cheaper and more decisive, and it makes the τ/ε thresholds (298-77)
matter less for the comparison itself.

---

## Synthesis: what this changes for ZUPA

1. **Simulator realism should be measured.** E1 provides a public real-garment set to score our
   backends against, and E2 shows parameter tuning is reliable for the quasi-static folds we use.
2. **The env interface design is sound and has a precedent.** E3 independently arrives at the same
   simulator-agnostic gripper abstraction as `zupa/envs/`, and offers a better grasp volume to adopt.
3. **Evaluation should use the continuous metrics we already log.** E5 shows comparisons on partial
   progress need fewer trials than pass/fail. E4 shows how to carry simulated results to the real
   robot with valid confidence intervals, using the matched-trial pairing the harness already has.

### Proposed follow-ups

- Score `GridClothSim` and `SoftGymClothSim` on the RGBench real-garment subset (E1).
- Try a box-shaped pinch volume with a squeeze step in `GridClothSim.grasp()` (E3).
- Add a continuous-metric sequential comparison next to the paired bootstrap in the analysis plan (E5).
- If the SO-101 demo goes ahead, pair each real trial with its simulated twin for a SureSim-style
  estimate (E4).

---

## References

[E1] W. Hu et al., AAAI 2026. <https://arxiv.org/abs/2511.06434> · <https://ojs.aaai.org/index.php/AAAI/article/view/38894>
[E2] Y. Ru et al., IROS 2025. <https://arxiv.org/abs/2503.16310>
[E3] A. Nayak et al., arXiv 2026. <https://arxiv.org/abs/2609.29340>
[E4] A. Badithela et al., arXiv 2025. <https://arxiv.org/abs/2510.04354>
[E5] D. Snyder et al., RSS 2026. <https://arxiv.org/abs/2603.13616>

*Note: sources spell the last author of E2 two ways, "Aragon-Camarasa" and "Aragon-Caramasa".
Confirm against the IROS proceedings before final submission.*
