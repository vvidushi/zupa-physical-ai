"""Shared demo encoder: frozen image backbone -> per-frame tokens and pooled ``z_demo``.

WORKFLOW 4.1 step 1. Model 1 (ACT) and Model 2 (Diffusion) use this module
VERBATIM, so the demo representation cannot drift between them; only their
action heads differ.

The backbone is frozen: ``requires_grad`` is off and it always runs in eval
mode, so encoding a demonstration at inference time can never update a weight
(the zero-update constraint). Current observations go through the same
backbone, so demo frames and live frames share one feature space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from interfaces.schema import Demo, Obs

DEFAULT_CAMERA = "cam_top"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet statistics
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class DemoEmbedding:
    tokens: torch.Tensor    # (T, D) one token per demo frame
    z_demo: torch.Tensor    # (D,)   temporal mean of the tokens


def _resnet18(pretrained: bool) -> tuple[nn.Module, int]:
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Identity()
    return net, 512


BACKBONES = {"resnet18": _resnet18}


class DemoEncoder(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True,
                 camera: str = DEFAULT_CAMERA, image_size: int = 224):
        super().__init__()
        self.backbone, self.dim = BACKBONES[backbone](pretrained)
        self.camera = camera
        self.image_size = image_size
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> DemoEncoder:
        super().train(mode)
        self.backbone.eval()        # frozen: batch-norm statistics never move
        return self

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def _images(self, frames: list[Obs]) -> torch.Tensor:
        return self._prep(np.stack([f.rgb[self.camera] for f in frames]))   # (N, H, W, 3) uint8

    def _prep(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear",
                          antialias=True, align_corners=False)
        return (x - _MEAN.to(x.device)) / _STD.to(x.device)

    @torch.no_grad()
    def encode_frames(self, frames: list[Obs]) -> torch.Tensor:
        """(N, D) features for a list of observations."""
        return self.backbone(self._images(frames))

    @torch.no_grad()
    def encode_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        """(N, D) features for a raw (N, H, W, 3) uint8 array (warehouse keyframes)."""
        return self.backbone(self._prep(rgb))

    @torch.no_grad()
    def encode_demo(self, demo: Demo) -> DemoEmbedding:
        tokens = self.encode_frames(demo.frames)
        return DemoEmbedding(tokens=tokens, z_demo=tokens.mean(dim=0))

    @torch.no_grad()
    def encode_obs(self, obs: Obs) -> torch.Tensor:
        """(D,) feature of the current observation."""
        return self.encode_frames([obs])[0]
