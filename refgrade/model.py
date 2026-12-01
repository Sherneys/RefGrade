"""M2 -- deep-learning estimator of theta.

    I, R (256 x 256)
      -> shared ResNet-18 encoder, global average pool      2 x 512
      -> fusion  concat[f_I, f_R, f_R - f_I]                1536
      -> Linear 1536-512, ReLU, Dropout 0.2                 512
      -> Linear 512-256, ReLU                               256
      -> Linear 256-26, tanh x slider range                 26 = theta

The encoder weights are shared so both images are described in the same
feature space, and the difference f_R - f_I hands the head "what changed"
directly. tanh keeps every output inside its slider range.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from . import sliders as S

INPUT_SIZE = 256
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class RefGradeNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # everything except the ImageNet classifier; ends in global avg-pool
        self.encoder = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten(1))
        self.head = nn.Sequential(
            nn.Linear(3 * 512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, S.NUM_SLIDERS),
        )
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("limits", S.limits(), persistent=False)

    def encode(self, srgb: Tensor) -> Tensor:
        if srgb.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
            srgb = F.interpolate(srgb, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", antialias=True, align_corners=False)
        return self.encoder((srgb - self.mean) / self.std)

    def forward(self, source_srgb: Tensor, reference_srgb: Tensor) -> Tensor:
        """Both inputs are display sRGB in [0, 1]; the source is the neutral
        render of the unedited photo. Returns theta, (B, 26)."""
        f_src, f_ref = self.encode(source_srgb), self.encode(reference_srgb)
        fused = torch.cat([f_src, f_ref, f_ref - f_src], dim=1)
        return torch.tanh(self.head(fused)) * self.limits

    def param_groups(self, lr_head: float, lr_encoder: float) -> list[dict]:
        """The pretrained encoder is fine-tuned gently; the new head learns fast."""
        return [
            {"params": self.encoder.parameters(), "lr": lr_encoder},
            {"params": self.head.parameters(), "lr": lr_head},
        ]


def save_checkpoint(path: str | Path, model: RefGradeNet, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), **extra}, tmp)
    tmp.replace(path)  # atomic: a job killed mid-write never leaves a broken checkpoint


def load_model(path: str | Path, device: str | torch.device = "cpu") -> RefGradeNet:
    """Load a trained M2 checkpoint, ready for inference."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = RefGradeNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()
