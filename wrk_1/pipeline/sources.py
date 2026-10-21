"""Registry of the public sources used by the Phase-0 pipeline.

Licences and counts were read from the upstream cards/APIs on the date in
`RETRIEVED`; re-verify before publishing anything derived from them.
"""
from __future__ import annotations

from dataclasses import dataclass

RETRIEVED = "2026-10-05"


@dataclass(frozen=True)
class Source:
    name: str
    title: str
    url: str
    licence: str
    modality: str
    role: str


SOURCES: dict[str, Source] = {
    "vrfolding": Source(
        name="vrfolding",
        title="VR-Folding (GarmentTracking, CVPR 2023)",
        url="https://huggingface.co/datasets/robotflow/vr-folding",
        licence="MIT",
        modality="4-view RGB-D merged to point clouds, cloth mesh, grasp vertex ids (VR hand demos)",
        role="garment state / grasp events; folding task, category Top subset",
    ),
    "agilex_fold": Source(
        name="agilex_fold",
        title="agilex_tian_fold_cloth (LeRobot v2.1, ARX5 bimanual teleoperation)",
        url="https://huggingface.co/datasets/villekuosmanen/agilex_tian_fold_cloth",
        licence="Apache-2.0",
        modality="3 RGB video streams @25 fps, 14-d joint action/state/effort",
        role="real robot video + actions; action-magnitude and episode-length statistics",
    ),
    "flatnfold": Source(
        name="flatnfold",
        title="Flat'n'Fold grasp-event benchmark CSVs (Zhuang et al., arXiv:2409.18297)",
        url="https://github.com/lipeng-zhuang521/flat-n-fold",
        licence="MIT (code repository; full dataset is on SharePoint and is not scripted)",
        modality="human demonstration hand poses at gripper-change events, per garment",
        role="garment/procedure balance and grasp-event counts for human demonstrations",
    ),
}
