"""Differentiable colour maths in PyTorch.

All image tensors are channel-first: ``(..., 3, H, W)``.
"sRGB" means display-encoded values in [0, 1]; "linear" means scene-linear
light with sRGB primaries (D65).
"""

from __future__ import annotations

import torch
from torch import Tensor

LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)

# linear sRGB (D65) <-> CIE XYZ
_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)
_D65_WHITE = (0.95047, 1.0, 1.08883)

# Scale that brings (L, a, b) to roughly ([0, 1], [-1, 1], [-1, 1])
LAB_SCALE = (100.0, 110.0, 110.0)


def luma(rgb: Tensor) -> Tensor:
    """Rec. 709 luminance weights. (..., 3, H, W) -> (..., H, W)."""
    r, g, b = rgb.unbind(-3)
    return LUMA_WEIGHTS[0] * r + LUMA_WEIGHTS[1] * g + LUMA_WEIGHTS[2] * b


def linear_to_srgb(x: Tensor) -> Tensor:
    """sRGB transfer function. Values above 1 are kept (extended range) so
    that later stages can still pull overexposed highlights back."""
    x = x.clamp_min(0.0)
    low = 12.92 * x
    # clamp inside pow so the unused branch never produces an infinite gradient
    high = 1.055 * x.clamp_min(0.0031308).pow(1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high)


def srgb_to_linear(x: Tensor) -> Tensor:
    x = x.clamp_min(0.0)
    low = x / 12.92
    high = ((x.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4)
    return torch.where(x <= 0.04045, low, high)


def _matmul3(matrix, x: Tensor) -> Tensor:
    m = torch.tensor(matrix, dtype=x.dtype, device=x.device)
    return torch.einsum("ij,...jhw->...ihw", m, x)


def _lab_f(t: Tensor) -> Tensor:
    d = 6.0 / 29.0
    return torch.where(t > d**3, t.clamp_min(d**3).pow(1.0 / 3.0), t / (3 * d * d) + 4.0 / 29.0)


def _lab_f_inv(f: Tensor) -> Tensor:
    d = 6.0 / 29.0
    return torch.where(f > d, f**3, 3 * d * d * (f - 4.0 / 29.0))


def linear_to_lab(linear: Tensor) -> Tensor:
    xyz = _matmul3(_RGB_TO_XYZ, linear)
    white = torch.tensor(_D65_WHITE, dtype=xyz.dtype, device=xyz.device).view(3, 1, 1)
    fx, fy, fz = _lab_f(xyz / white).unbind(-3)
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=-3)


def srgb_to_lab(srgb: Tensor) -> Tensor:
    """sRGB in [0, 1] -> CIE L*a*b* (D65). L in [0, 100]."""
    return linear_to_lab(srgb_to_linear(srgb))


def lab_to_srgb(lab: Tensor) -> Tensor:
    """CIE L*a*b* -> sRGB. Out-of-gamut values are not clipped here."""
    L, a, b = lab.unbind(-3)
    fy = (L + 16.0) / 116.0
    f = torch.stack([fy + a / 500.0, fy, fy - b / 200.0], dim=-3)
    white = torch.tensor(_D65_WHITE, dtype=lab.dtype, device=lab.device).view(3, 1, 1)
    xyz = _lab_f_inv(f) * white
    return linear_to_srgb(_matmul3(_XYZ_TO_RGB, xyz))


def srgb_to_lab_normalised(srgb: Tensor) -> Tensor:
    """Lab scaled so every channel has a comparable numeric range."""
    scale = torch.tensor(LAB_SCALE, dtype=srgb.dtype, device=srgb.device).view(3, 1, 1)
    return srgb_to_lab(srgb) / scale


def delta_e_2000(lab1: Tensor, lab2: Tensor) -> Tensor:
    """CIEDE2000 colour difference per pixel. (..., 3, H, W) -> (..., H, W)."""
    L1, a1, b1 = lab1.unbind(-3)
    L2, a2, b2 = lab2.unbind(-3)
    eps = 1e-12

    c1 = torch.sqrt(a1**2 + b1**2 + eps)
    c2 = torch.sqrt(a2**2 + b2**2 + eps)
    c_bar7 = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - torch.sqrt(c_bar7 / (c_bar7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p = torch.sqrt(a1p**2 + b1**2 + eps)
    c2p = torch.sqrt(a2p**2 + b2**2 + eps)
    h1p = torch.rad2deg(torch.atan2(b1, a1p)) % 360.0
    h2p = torch.rad2deg(torch.atan2(b2, a2p)) % 360.0

    grey = (c1p * c2p) < 1e-10
    d_lp = L2 - L1
    d_cp = c2p - c1p
    dh = h2p - h1p
    dhp = torch.where(dh.abs() <= 180, dh, torch.where(dh > 180, dh - 360, dh + 360))
    dhp = torch.where(grey, torch.zeros_like(dhp), dhp)
    d_hp = 2 * torch.sqrt(c1p * c2p) * torch.sin(torch.deg2rad(dhp) / 2)

    l_bar = (L1 + L2) / 2
    c_barp = (c1p + c2p) / 2
    h_sum = h1p + h2p
    h_bar = torch.where(
        (h1p - h2p).abs() <= 180,
        h_sum / 2,
        torch.where(h_sum < 360, (h_sum + 360) / 2, (h_sum - 360) / 2),
    )
    h_bar = torch.where(grey, h_sum, h_bar)

    def cosd(x):
        return torch.cos(torch.deg2rad(x))

    t = 1 - 0.17 * cosd(h_bar - 30) + 0.24 * cosd(2 * h_bar) + 0.32 * cosd(3 * h_bar + 6) - 0.20 * cosd(4 * h_bar - 63)
    d_theta = 30 * torch.exp(-(((h_bar - 275) / 25) ** 2))
    c_barp7 = c_barp**7
    r_c = 2 * torch.sqrt(c_barp7 / (c_barp7 + 25.0**7))
    s_l = 1 + 0.015 * (l_bar - 50) ** 2 / torch.sqrt(20 + (l_bar - 50) ** 2)
    s_c = 1 + 0.045 * c_barp
    s_h = 1 + 0.015 * c_barp * t
    r_t = -torch.sin(torch.deg2rad(2 * d_theta)) * r_c

    term = (d_lp / s_l) ** 2 + (d_cp / s_c) ** 2 + (d_hp / s_h) ** 2 + r_t * (d_cp / s_c) * (d_hp / s_h)
    return torch.sqrt(term.clamp_min(0.0) + eps)


# ProPhoto / ROMM RGB (D50, gamma 1.8) -> linear sRGB (D65), Bradford-adapted.
# MIT-Adobe FiveK expert TIFFs are stored in ProPhoto RGB.
_PROPHOTO_TO_SRGB = (
    (2.0341926, -0.7274198, -0.3067655),
    (-0.2288108, 1.2317292, -0.0029184),
    (-0.0085649, -0.1532726, 1.1618375),
)


def prophoto_to_linear_srgb(x: Tensor) -> Tensor:
    """ProPhoto-encoded values in [0, 1] -> scene-linear sRGB primaries."""
    x = x.clamp_min(0.0)
    linear = torch.where(x < 16 * (1.0 / 512.0), x / 16.0, x.clamp_min(1e-6).pow(1.8))
    return _matmul3(_PROPHOTO_TO_SRGB, linear)


__all__ = [
    "LAB_SCALE",
    "LUMA_WEIGHTS",
    "delta_e_2000",
    "lab_to_srgb",
    "linear_to_lab",
    "linear_to_srgb",
    "luma",
    "prophoto_to_linear_srgb",
    "srgb_to_lab",
    "srgb_to_lab_normalised",
    "srgb_to_linear",
]
