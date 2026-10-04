# References

Links and citations only. The PDFs themselves are not committed — this repository
is public and the papers are copyrighted.

## Baseline

Heppert, N., Argus, M., Welschehold, T., Brox, T., & Valada, A. (2024).
*DITTO: Demonstration Imitation by Trajectory Transformation.* arXiv:2403.15203v2.
<http://ditto.cs.uni-freiburg.de/>

Reproduction target — **Table II**, relative trajectory pose errors:

| Correspondence | Detection | Rotation [rad] | Translation [m] |
|---|---|---|---|
| RAFT | – | 0.2243 | 0.0401 |
| RAFT | CNOS | 0.2288 | 0.0441 |
| **LoFTR** | **–** | **0.2226** | **0.0387** |
| LoFTR | CNOS | 0.2417 | 0.0437 |

Secondary — Table I(a), tracking inlier rate: LoFTR 89.4%, RAFT 88.2%.

> The paper reports **no quantitative task-success rates**; Section IV-D is qualitative
> prose. Our garment success numbers for DITTO are therefore a contribution, not only a
> reproduction. The arXiv v2 (2 Oct 2024) states no venue — do not cite a conference
> without verifying it.

## Policy architectures

Chi, C., Xu, Z., Feng, S., Cousineau, E., Du, Y., Burchfiel, B., Tedrake, R., & Song, S. (2023).
*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS. arXiv:2303.04137.

Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023).
*Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS. arXiv:2304.13705.

Huang, W., Wang, C., Zhang, R., Li, Y., Wu, J., & Fei-Fei, L. (2023).
*VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models.* CoRL.

## Cloth and world models

*Learning to Unfold Cloth: Scaling Up World Models to Deformable Object Manipulation.*
<!-- TODO: verify authors, year and arXiv id before citing -->

## Datasets and environments

Flat'n'Fold — <https://arxiv.org/abs/2409.18297> <!-- TODO: verify author list -->
BiFold — <https://arxiv.org/abs/2501.16458> <!-- TODO: verify author list -->
VR-Folding — HuggingFace <!-- TODO: confirm garment categories from the dataset card -->
SoftGym — Lin, X., Wang, Y., Olkin, J., & Held, D. (2020). CoRL.
GarmentLab / ClothesNet — de-scoped from 298A, see WORKFLOW.md §5.4

## Evaluation protocol

*The Imitator Game* — L0–L3 generalization ladder, used as protocol only, never as training data.
<!-- TODO: year conflict unresolved. Team documents cite 2024; the arXiv id on file
     (2608.22301) indicates 2026. Resolve before the next submission. -->
