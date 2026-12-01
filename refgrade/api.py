"""One entry point for all estimators.

    b0  Reinhard colour transfer            image only, no sliders
    m1  classical optimisation of theta     sliders, seconds per image
    m2  ResNet-18 regressor                 sliders, one forward pass
    a2  hybrid: M2 prediction refined by M1 sliders

(A1, the theta-loss-only ablation, is ``m2`` with a different checkpoint.)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .model import INPUT_SIZE, RefGradeNet
from .optimize import M1Config, estimate_theta
from .pipeline import neutral_render, render
from .preprocess import resize_square
from .reinhard import reinhard_transfer

METHODS = ("b0", "m1", "m2", "a2")
METHOD_LABELS = {
    "b0": "B0 - Reinhard colour transfer",
    "m1": "M1 - classical optimisation",
    "m2": "M2 - deep learning",
    "a2": "A2 - hybrid (M2 refined by M1)",
}


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def estimate(
    method: str,
    source_linear: Tensor,
    reference_srgb: Tensor,
    model: RefGradeNet | None = None,
    m1: M1Config | None = None,
    refine_steps: int = 100,
) -> Tensor:
    """Estimate theta for a batch. Inputs are (B, 3, H, W); returns (B, 26)."""
    if method == "m1":
        return estimate_theta(source_linear, reference_srgb, m1)[0]
    if method in ("m2", "a2"):
        if model is None:
            raise ValueError(f"method '{method}' needs a trained M2 checkpoint")
        with torch.no_grad():
            src = neutral_render(resize_square(source_linear, INPUT_SIZE))
            ref = resize_square(reference_srgb, INPUT_SIZE).clamp(0, 1)
            theta = model(src, ref)
        if method == "m2":
            return theta
        # A2: start M1 from the network's answer and take a short, careful descent
        cfg = replace(m1 or M1Config(), steps=refine_steps, lr=0.02)
        return estimate_theta(source_linear, reference_srgb, cfg, theta_init=theta)[0]
    raise ValueError(f"unknown method '{method}'; choose from {METHODS}")


def apply(
    method: str,
    source_linear: Tensor,
    reference_srgb: Tensor,
    model: RefGradeNet | None = None,
    m1: M1Config | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run a method on a batch. Returns ``(edited sRGB, theta or None)``."""
    if method == "b0":
        with torch.no_grad():
            return reinhard_transfer(neutral_render(source_linear), reference_srgb), None
    theta = estimate(method, source_linear, reference_srgb, model, m1)
    with torch.no_grad():
        return render(source_linear, theta), theta


@dataclass
class GradeResult:
    method: str
    image: Tensor  # (3, H, W) edited photo, sRGB, at the source's full resolution
    theta: Tensor | None  # (26,) slider values; None for B0
    seconds: float


def grade(
    source_linear: Tensor,
    reference_srgb: Tensor,
    method: str = "m1",
    model: RefGradeNet | None = None,
    m1: M1Config | None = None,
    device: str | torch.device = "cpu",
) -> GradeResult:
    """Grade one photo. Sliders are estimated on small copies of the images;
    the edit is then rendered on the full-resolution source."""
    device = torch.device(device)
    src = source_linear.to(device)[None]
    ref = reference_srgb.to(device)[None]
    start = time.perf_counter()
    image, theta = apply(method, src, ref, model, m1)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return GradeResult(method, image[0].cpu(), None if theta is None else theta[0].cpu(), seconds)
