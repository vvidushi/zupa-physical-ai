# Literature Survey — 298-74

**Prepared October 22, 2026**  
**Project:** ZUPA — Zero-Update Procedure Acquisition

## Project question

ZUPA asks whether a robot can carry out a previously unseen garment-folding procedure after seeing one human video, with no test-time update to model weights. The project abstract proposes a controlled comparison of DITTO and four model families on shared data, observations, actions, and evaluation. Recent work makes the motivation timely, but it also means that “folding from one demonstration” by itself is not a sufficient novelty claim. The defensible contribution is the zero-update, withheld-procedure comparison under a common garment-folding protocol, with failures and limits reported.

## Recent work and relevance

| Area and representative work | Main contribution | Relevance and limitation for ZUPA |
|---|---|---|
| Demonstration-conditioned cloth manipulation — Mo et al., *Foldsformer* (2023) [1] | Uses space-time attention to condition sequential cloth actions on a general demonstration; evaluates multiple folding tasks in simulation and reports transfer to a physical setup. | Establishes that demonstration-conditioned multi-step cloth manipulation predates ZUPA. ZUPA should distinguish its test-time no-update rule, held-out procedure compositions, and matched comparison rather than claim the first one-demo cloth-folding system. |
| Cloth data — Zhuang et al., *Flat’n’Fold* (2024) [2] | Provides synchronized multimodal garment data, including 1,212 human and 887 robot demonstrations across 44 garments and eight categories, and evaluates grasp-point prediction and subtask decomposition. | A relevant perception and manipulation resource. Its available modalities and access conditions must be verified against the data slice actually obtained; dataset size alone does not establish that the project has access to the complete release. |
| Language-conditioned folding — Barbany et al., *BiFold* (2025) [3] | Uses a vision-language model to map language instructions to bimanual folding actions and reports transfer across instructions, garments, and environments. | Shows progress on semantic conditioning in garment folding. Its task input is language, so it does not test whether a policy infers a new procedure from one human video without updating weights. |
| Cloth benchmark — De Gusseme et al., *ICRA 2024 Cloth Competition* (2025 preprint) [4] | Reports a head-to-head benchmark for in-air cloth-unfolding grasp selection, with 11 participating teams and an expanded set of 679 demonstrations across 34 garments. | Supports the need for shared protocols and independent evaluation. It measures grasp selection for unfolding, not multi-step garment folding or one-video procedure transfer, so its scores cannot be compared directly with ZUPA’s proposed success rate. |
| Generalization benchmark — Zhou et al., *The Imitator Game* (2026 preprint) [5] | Organizes imitation into four levels, from close scene matching through unseen tasks, and reports a substantial challenge at the unseen-task level across evaluated models. | Closely motivates ZUPA’s L0–L3 evaluation structure and held-out procedures. Its benchmark is broader than garment folding, and its reported fine-tuning experiments do not satisfy ZUPA’s no-test-time-update condition. Use the levels as protocol inspiration, not as a directly comparable baseline or training source. |
| Feedback and cloth dynamics — Longhini et al., *AdaFold* (2024), and Rome et al., *Learning to Unfold Cloth* (2026) [6, 7] | AdaFold uses RGB-D cloth representations and feedback-driven replanning; *Learning to Unfold Cloth* scales a world-model approach to simulated and physical in-air unfolding. | These works support the project’s interest in feedback, world models, and recovery. Their focus is trajectory adaptation or unfolding, rather than transferring an unseen folding procedure from a single human video under ZUPA’s matched zero-update protocol. |
| Action-policy foundations — Zhao et al., *ALOHA / ACT* (2023), and Chi et al., *Diffusion Policy* (2023) [8, 9] | ACT predicts action chunks for bimanual manipulation; Diffusion Policy models multimodal action sequences. | They motivate two proposed policy families, but their reported results do not establish one-human-video, unseen-cloth-procedure performance. ZUPA must evaluate the shared demonstration-conditioning interface as part of the system and document pretraining and data differences. |
| Trajectory-transfer baseline — Heppert et al., *DITTO* (2024) [10] | Transfers demonstrated object motion through trajectory transformation and reports trajectory pose-estimation results. | A useful reference condition for testing trajectory-level transfer. The project’s own reference notes identify Table II pose errors (LoFTR: 0.2226 rad rotation and 0.0387 m translation) and state that the paper does not report quantitative garment-folding success rates. These pose errors must not be presented as task-success rates. |

## Comparison with the project abstract

The abstract’s central question—whether policy representations transfer one human video to an unseen folding procedure without test-time weight updates—is a meaningful synthesis of prior imitation, cloth-manipulation, and generalization work. The literature supports testing it; it does not establish in advance that one model will succeed or that the proposed benchmark is the first to study demonstration-conditioned cloth manipulation.

The strongest distinction is the experimental protocol: freeze model weights before testing, hold out procedure compositions, give each method the same task demonstration and evaluation conditions, and report success and failure across the generalization levels. The Imitator Game suggests that unseen tasks are substantially harder than close-scene imitation, while cloth-specific work highlights perception, deformable dynamics, and the need for controlled evaluation. Together, these findings support the abstract’s focus on generalization and robustness, while making the protocol and measured evidence essential to the contribution.

Two claims in the abstract need reconciliation with the repository before they are repeated as established facts:

1. **Flat’n’Fold access:** the abstract’s project-information block says access is “Obtained,” but the Linear task export says the request was submitted and remained pending, and Liza’s data/perception plan still marks access as pending. Confirm the full dataset access and the precise modalities/terms before describing it as obtained.
2. **DITTO result:** the abstract refers to DITTO “task success rates in Table 1,” while the repository’s baseline notes describe Table II pose errors and explicitly say no quantitative task-success rate is reported. Keep the claims separate: cite the published pose-estimation results as such, and label any garment success measurement as a new project evaluation.

The abstract also presents FoldDemo-60 as a 60-video benchmark, while the data plan says IRB and consent requirements still need confirmation. Describe this as planned until institutional requirements and participant consent are confirmed and collection is permitted.

## Conclusion

Recent work has advanced garment datasets, language-conditioned folding, demonstration-conditioned control, cloth feedback, and imitation benchmarks. It also narrows the novelty claim: ZUPA should present itself as a controlled study of zero-update transfer to held-out garment-folding procedures, not as the first system to fold cloth from demonstrations. The abstract’s claims about access, permissions, and baseline metrics should match verified records before submission.

## References

1. K. Mo et al., “Foldsformer: Learning Sequential Multi-Step Cloth Manipulation With Space-Time Attention,” arXiv:2301.03003, 2023. [arXiv](https://arxiv.org/abs/2301.03003).
2. L. Zhuang et al., “Flat’n’Fold: A Diverse Multi-Modal Dataset for Garment Perception and Manipulation,” arXiv:2409.18297, 2024. [arXiv](https://arxiv.org/abs/2409.18297).
3. O. Barbany, A. Colomé, and C. Torras, “BiFold: Bimanual Cloth Folding with Language Guidance,” arXiv:2501.16458, 2025. [arXiv](https://arxiv.org/abs/2501.16458).
4. V.-L. De Gusseme et al., “A Dataset and Benchmark for Robotic Cloth Unfolding Grasp Selection: The ICRA 2024 Cloth Competition,” arXiv:2508.16749, 2025. [arXiv](https://arxiv.org/abs/2508.16749).
5. X. Zhou et al., “The Imitator Game: Benchmarking Robot Imitative Ability Beyond Action Prediction,” arXiv:2608.22301, 2026. [arXiv](https://arxiv.org/abs/2608.22301).
6. A. Longhini, M. C. Welle, Z. Erickson, and D. Kragic, “AdaFold: Adapting Folding Trajectories of Cloths via Feedback-loop Manipulation,” arXiv:2403.06210, 2024. [arXiv](https://arxiv.org/abs/2403.06210).
7. J. Rome, S. James, and S. Ramamoorthy, “Learning to Unfold Cloth: Scaling Up World Models to Deformable Object Manipulation,” arXiv:2602.16675, 2026. [arXiv](https://arxiv.org/abs/2602.16675).
8. T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware,” arXiv:2304.13705, 2023. [arXiv](https://arxiv.org/abs/2304.13705).
9. C. Chi et al., “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion,” arXiv:2303.04137, 2023. [arXiv](https://arxiv.org/abs/2303.04137).
10. N. Heppert et al., “DITTO: Demonstration Imitation by Trajectory Transformation,” arXiv:2403.15203v2, 2024. [arXiv](https://arxiv.org/abs/2403.15203v2).
