"""Losses that compare the *look* of two images of different scenes.

The reference shows another scene, so pixels cannot be compared directly.
Instead both images are summarised by colour statistics in CIE Lab and the
statistics are compared:

    hist     soft histograms of L, a, b and chroma (32 bins, Gaussian kernel),
             compared with the earth mover's distance (L1 between CDFs)
    moments  mean and standard deviation of each channel
    ab       a joint soft histogram over (a, b), which keeps the hue structure
             that the 1-D histograms lose
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from . import sliders as S
from .color import srgb_to_lab_normalised


def soft_histogram(x: Tensor, bins: int, lo: float, hi: float) -> Tensor:
    """Differentiable histogram. (B, N) values -> (B, bins), summing to 1.

    A hard histogram has zero gradient almost everywhere. Here each value
    spreads over neighbouring bins with a Gaussian kernel one bin wide, so
    moving a pixel value moves mass smoothly between bins."""
    centres = torch.linspace(lo, hi, bins, dtype=x.dtype, device=x.device)
    width = (hi - lo) / (bins - 1)
    d = (x.clamp(lo, hi).unsqueeze(-1) - centres) / width
    w = torch.exp(-0.5 * d * d)
    w = w / w.sum(dim=-1, keepdim=True)
    return w.mean(dim=1)


def soft_histogram_2d(x: Tensor, y: Tensor, bins: int, lo: float, hi: float) -> Tensor:
    """Joint soft histogram. (B, N), (B, N) -> (B, bins, bins), summing to 1."""
    centres = torch.linspace(lo, hi, bins, dtype=x.dtype, device=x.device)
    width = (hi - lo) / (bins - 1)

    def assign(v: Tensor) -> Tensor:
        d = (v.clamp(lo, hi).unsqueeze(-1) - centres) / width
        w = torch.exp(-0.5 * d * d)
        return w / w.sum(dim=-1, keepdim=True)

    return torch.einsum("bni,bnj->bij", assign(x), assign(y)) / x.shape[1]


@dataclass
class StyleStats:
    hist: Tensor  # (B, 4, bins)   L, a, b, chroma
    mean: Tensor  # (B, 3)
    std: Tensor  # (B, 3)
    ab: Tensor  # (B, ab_bins, ab_bins)


def style_stats(srgb: Tensor, bins: int = 32, ab_bins: int = 16) -> StyleStats:
    """Colour statistics of an sRGB image batch (B, 3, H, W)."""
    lab = srgb_to_lab_normalised(srgb).flatten(-2)  # (B, 3, N)
    L, a, b = lab.unbind(1)
    chroma = torch.sqrt(a**2 + b**2 + 1e-8)
    hist = torch.stack(
        [
            soft_histogram(L, bins, 0.0, 1.0),
            soft_histogram(a, bins, -1.0, 1.0),
            soft_histogram(b, bins, -1.0, 1.0),
            soft_histogram(chroma, bins, 0.0, 1.2),
        ],
        dim=1,
    )
    return StyleStats(hist=hist, mean=lab.mean(-1), std=lab.std(-1), ab=soft_histogram_2d(a, b, ab_bins, -1.0, 1.0))


def histogram_distance(h1: Tensor, h2: Tensor, metric: str = "emd") -> Tensor:
    """Distance between histograms along the last axis.

    ``emd`` (L1 between the cumulative histograms) still has a useful gradient
    when the two histograms do not overlap; plain ``l1`` does not."""
    if metric == "emd":
        return (h1.cumsum(-1) - h2.cumsum(-1)).abs().mean(-1)
    if metric == "l1":
        return (h1 - h2).abs().sum(-1) / 2
    raise ValueError(f"unknown histogram metric: {metric}")


@dataclass
class StyleLossWeights:
    hist: float = 1.0
    moments: float = 1.0
    ab: float = 0.25
    metric: str = "emd"


def style_loss(pred: StyleStats, ref: StyleStats, weights: StyleLossWeights | None = None) -> Tensor:
    """Per-sample look distance between two sets of statistics. -> (B,)"""
    w = weights or StyleLossWeights()
    loss = pred.mean.new_zeros(pred.mean.shape[0])
    if w.hist:
        loss = loss + w.hist * histogram_distance(pred.hist, ref.hist, w.metric).sum(-1)
    if w.moments:
        loss = loss + w.moments * ((pred.mean - ref.mean).abs() + (pred.std - ref.std).abs()).sum(-1)
    if w.ab:
        loss = loss + w.ab * (pred.ab - ref.ab).abs().flatten(1).sum(-1) / 2
    return loss


def sparsity(theta: Tensor) -> Tensor:
    """L1 norm of the normalised sliders, per sample. Favours explanations
    that use few sliders, which is what makes the result readable."""
    return S.normalise(theta).abs().sum(-1)


def lab_l1(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    """Mean absolute Lab difference between two renders of the *same* scene."""
    return (srgb_to_lab_normalised(pred_srgb) - srgb_to_lab_normalised(target_srgb)).abs().mean(dim=(1, 2, 3))


def theta_l1(pred: Tensor, target: Tensor) -> Tensor:
    """Mean absolute slider error in normalised units. -> (B,)"""
    return (S.normalise(pred) - S.normalise(target)).abs().mean(-1)


THETA_LOSSES = ("l1", "l2", "huber")


def theta_loss(pred: Tensor, target: Tensor, kind: str = "l1", delta: float = 0.25) -> Tensor:
    """Slider error in normalised units, as a training loss. -> (B,)

    ``l1`` is the brief's loss. The answer that minimises it is the median, and
    half of all sampled slider values are exactly zero, so it holds a slider at
    zero until the network is sure it moved. ``l2`` aims at the mean instead,
    which moves as soon as there is any evidence. ``huber`` is l2 for errors
    below ``delta`` and l1 above it.
    """
    err = S.normalise(pred) - S.normalise(target)
    if kind == "l1":
        return err.abs().mean(-1)
    if kind == "l2":
        return err.square().mean(-1)
    if kind == "huber":
        return F.huber_loss(err, torch.zeros_like(err), delta=delta, reduction="none").mean(-1)
    raise ValueError(f"unknown theta loss '{kind}', expected one of {THETA_LOSSES}")


def downsample_for_stats(srgb: Tensor, size: int = 64) -> Tensor:
    """Statistics do not need resolution; shrinking keeps histograms cheap."""
    if srgb.shape[-1] <= size and srgb.shape[-2] <= size:
        return srgb
    return F.interpolate(srgb, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
