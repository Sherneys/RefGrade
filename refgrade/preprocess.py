"""Preprocessing.

P1  Gaussian-pyramid downsampling (+ Lab conversion, see refgrade.color)
        blur before subsampling so fine texture does not alias into false
        colour and skew the colour statistics.
P2  Poisson-Gaussian sensor noise (training augmentation) and an
    edge-preserving bilateral filter (statistics branch)
        real references are noisy web JPEGs / high-ISO shots; noise widens
        histograms, so the estimator would over-boost contrast and saturation.

All functions take ``(B, 3, H, W)`` or ``(3, H, W)`` float tensors.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_BINOMIAL_5 = (1.0, 4.0, 6.0, 4.0, 1.0)  # the classic Burt-Adelson pyramid kernel


def _batched(x: Tensor) -> tuple[Tensor, bool]:
    return (x.unsqueeze(0), True) if x.dim() == 3 else (x, False)


# ---------------------------------------------------------------------------
# P1: Gaussian pyramid
# ---------------------------------------------------------------------------
def gaussian_blur5(x: Tensor) -> Tensor:
    """Separable 5-tap binomial (approximately Gaussian, sigma ~ 1) blur."""
    x, single = _batched(x)
    k = torch.tensor(_BINOMIAL_5, dtype=x.dtype, device=x.device) / 16.0
    c = x.shape[1]
    x = F.pad(x, (2, 2, 2, 2), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, 5).expand(c, 1, 1, 5), groups=c)
    x = F.conv2d(x, k.view(1, 1, 5, 1).expand(c, 1, 5, 1), groups=c)
    return x.squeeze(0) if single else x


def pyramid_down(x: Tensor) -> Tensor:
    """One pyramid level: blur, then keep every second pixel."""
    return gaussian_blur5(x)[..., ::2, ::2]


def pyramid_downsample(x: Tensor, long_side: int = 512) -> Tensor:
    """Repeated blur-then-halve until one more halving would go below
    ``long_side``, then a final anti-aliased resize to hit the size exactly.
    Images already at or below the target are returned unchanged."""
    x, single = _batched(x)
    while max(x.shape[-2:]) >= 2 * long_side and min(x.shape[-2:]) >= 10:
        x = pyramid_down(x)
    h, w = x.shape[-2:]
    if max(h, w) > long_side:
        scale = long_side / max(h, w)
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return x.squeeze(0) if single else x


def naive_subsample(x: Tensor, long_side: int = 512) -> Tensor:
    """Nearest-pixel decimation with no blur. Only for the before/after
    aliasing figure; never use this for real data."""
    step = max(1, math.ceil(max(x.shape[-2:]) / long_side))
    return x[..., ::step, ::step]


def resize_square(x: Tensor, size: int) -> Tensor:
    """Pyramid down, then squash to ``size x size``. Aspect ratio is ignored
    on purpose: the estimators only use global colour statistics."""
    x, single = _batched(x)
    x = pyramid_downsample(x, long_side=max(size, 2 * size - 1))
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.squeeze(0) if single else x


# ---------------------------------------------------------------------------
# P2: noise and denoising
# ---------------------------------------------------------------------------
def add_sensor_noise(
    linear: Tensor,
    shot: Tensor | float,
    read: Tensor | float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Poisson-Gaussian sensor noise on a scene-linear image.

    Photon (shot) noise has variance proportional to the signal and read noise
    has constant variance, so  var = shot * x + read**2.  The Poisson part is
    drawn from its Gaussian approximation, which is accurate at these signal
    levels and keeps the operation cheap."""
    x, single = _batched(linear)
    shot = torch.as_tensor(shot, dtype=x.dtype, device=x.device).reshape(-1, 1, 1, 1)
    read = torch.as_tensor(read, dtype=x.dtype, device=x.device).reshape(-1, 1, 1, 1)
    sigma = torch.sqrt(shot * x.clamp_min(0.0) + read**2)
    if generator is None:
        noise = torch.randn_like(x)
    else:  # seeded draws happen on the generator's device, then move
        noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=generator.device).to(x.device)
    out = (x + sigma * noise).clamp_min(0.0)
    return out.squeeze(0) if single else out


def random_noise_levels(
    n: int,
    generator: torch.Generator | None = None,
    shot_range: tuple[float, float] = (1e-4, 1e-2),
    read_range: tuple[float, float] = (5e-4, 1e-2),
) -> tuple[Tensor, Tensor]:
    """Log-uniform shot gain and read-noise sigma, one pair per image; this
    spans roughly base ISO to a clearly noisy high-ISO frame."""

    def log_uniform(lo: float, hi: float) -> Tensor:
        u = torch.rand(n, generator=generator)
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    return log_uniform(*shot_range), log_uniform(*read_range)


def bilateral_filter(x: Tensor, sigma_space: float = 2.0, sigma_range: float = 0.1, radius: int | None = None) -> Tensor:
    """Edge-preserving smoothing.

    Each pixel becomes a weighted mean of its neighbours, where the weight
    falls off with spatial distance (``sigma_space``, pixels) and with colour
    difference (``sigma_range``, in the image's own units). Flat regions are
    averaged, which removes noise; across an edge the colour difference is
    large, so the edge is left sharp."""
    x, single = _batched(x)
    radius = radius if radius is not None else max(1, math.ceil(2 * sigma_space))
    h, w = x.shape[-2:]
    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    num = torch.zeros_like(x)
    den = torch.zeros_like(x[:, :1])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[..., radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            spatial = math.exp(-(dx * dx + dy * dy) / (2 * sigma_space**2))
            diff2 = ((shifted - x) ** 2).sum(dim=1, keepdim=True)
            weight = spatial * torch.exp(-diff2 / (2 * sigma_range**2))
            num = num + weight * shifted
            den = den + weight
    out = num / den
    return out.squeeze(0) if single else out
