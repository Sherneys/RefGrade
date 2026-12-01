"""M1 -- classical optimisation of theta.

Start from theta = 0, render E(I; theta), compare its colour statistics with
the reference's, and follow the gradient with Adam. No training data is
needed; the differentiable pipeline does all the work.

    loss = style_loss(stats(E(I; theta)), stats(R)) + l1 * ||theta||_1
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from . import sliders as S
from .color import linear_to_srgb, srgb_to_linear
from .losses import StyleLossWeights, sparsity, style_loss, style_stats
from .pipeline import render
from .preprocess import bilateral_filter, resize_square


@dataclass
class M1Config:
    steps: int = 300
    lr: float = 0.05  # Adam step, in normalised slider units
    size: int = 96  # working resolution (statistics do not need more)
    bins: int = 32
    l1: float = 1e-2  # weight of the sparsity prior
    bilateral: bool = True  # denoise both images before taking statistics
    snap: float = 0.02  # |normalised value| below this is reported as 0
    weights: StyleLossWeights = field(default_factory=StyleLossWeights)


def prepare_pair(source_linear: Tensor, reference_srgb: Tensor, cfg: M1Config) -> tuple[Tensor, Tensor]:
    """Shrink both images to the working size and, if enabled, bilateral-filter
    them. The edit is a per-pixel colour map, so filtering the source once up
    front is equivalent to filtering every render inside the loop."""
    src = resize_square(source_linear, cfg.size)
    ref = resize_square(reference_srgb, cfg.size).clamp(0.0, 1.0)
    if cfg.bilateral:
        # Filter in display space, where the range sigma is perceptually even.
        src = srgb_to_linear(bilateral_filter(linear_to_srgb(src)))
        ref = bilateral_filter(ref)
    return src, ref


def estimate_theta(
    source_linear: Tensor,
    reference_srgb: Tensor,
    cfg: M1Config | None = None,
    theta_init: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """Estimate the sliders that give ``source`` the look of ``reference``.

    source_linear   (B, 3, H, W) or (3, H, W), scene-linear
    reference_srgb  (B, 3, H', W') or (3, H', W'), display sRGB
    theta_init      optional starting point (used by the hybrid A2)

    Returns ``(theta, info)`` with theta of shape (B, 26) or (26,) and
    ``info["loss"]`` the per-step loss history, shape (steps, B)."""
    cfg = cfg or M1Config()
    single = source_linear.dim() == 3
    if single:
        source_linear, reference_srgb = source_linear.unsqueeze(0), reference_srgb.unsqueeze(0)
        theta_init = None if theta_init is None else theta_init.reshape(1, -1)

    with torch.no_grad():
        src, ref = prepare_pair(source_linear, reference_srgb, cfg)
        ref_stats = style_stats(ref, bins=cfg.bins)

    batch = src.shape[0]
    lim = S.limits(src.device, src.dtype)
    # Optimise in normalised units so one learning rate suits every slider.
    unit = src.new_zeros(batch, S.NUM_SLIDERS) if theta_init is None else (theta_init.to(src) / lim).clamp(-1, 1).clone()
    unit.requires_grad_(True)
    optimiser = torch.optim.Adam([unit], lr=cfg.lr)

    best_loss = src.new_full((batch,), float("inf"))
    best_unit = unit.detach().clone()
    history = []
    for _ in range(cfg.steps):
        optimiser.zero_grad(set_to_none=True)
        theta = unit * lim
        stats = style_stats(render(src, theta), bins=cfg.bins)
        loss = style_loss(stats, ref_stats, cfg.weights) + cfg.l1 * sparsity(theta)
        with torch.no_grad():
            better = loss < best_loss
            best_loss = torch.where(better, loss, best_loss)
            best_unit[better] = unit.detach()[better]
            history.append(loss.detach())
        loss.sum().backward()
        optimiser.step()
        with torch.no_grad():
            unit.clamp_(-1.0, 1.0)  # project back into the slider ranges

    with torch.no_grad():
        final = style_loss(style_stats(render(src, unit * lim), bins=cfg.bins), ref_stats, cfg.weights) + cfg.l1 * sparsity(unit * lim)
        better = final < best_loss
        best_unit[better] = unit.detach()[better]
        best_loss = torch.where(better, final, best_loss)
        best_unit[best_unit.abs() < cfg.snap] = 0.0
        theta = best_unit * lim

    info = {"loss": torch.stack(history).cpu(), "final_loss": best_loss.cpu()}
    return (theta[0] if single else theta), info
