"""The shared, differentiable 26-slider edit pipeline E(I; theta).

    input   scene-linear RGB (sRGB primaries), (B, 3, H, W) or (3, H, W)
    theta   slider values, (B, 26) or (26,)  -- see refgrade.sliders
    output  display sRGB in [0, 1], same shape as the input

Stages, in order:

    1. white balance   temperature / tint -> per-channel gains          linear
    2. exposure        multiply by 2**EV                                linear
    3. gamma           linear -> sRGB display encoding
    4. tone            contrast S-curve; highlights / shadows / whites /
                       blacks through smooth luminance masks            display
    5. HSL             8 hue bands with Gaussian (von Mises) weights;
                       per-band hue shift and saturation                display
    6. sat / vibrance  global chroma scale; vibrance boosts low-chroma
                       pixels more                                      display

Tone runs on display-encoded values (after gamma) because the tone sliders are
defined perceptually: the S-curve pivots on perceptual mid-grey and lifting the
blacks needs an additive offset at encoded black. There are no learned weights
and every stage is differentiable, so an image loss sends gradients back to
theta.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from . import sliders as S
from .color import LUMA_WEIGHTS, linear_to_srgb, luma

# ---------------------------------------------------------------------------
# What a slider value of 1.0 means. These set the strength of each control and
# are the only "calibration" constants in the renderer.
# ---------------------------------------------------------------------------
TEMP_STOPS = 0.45  # red/blue gain in stops at temperature = 1
TINT_STOPS = 0.30  # green gain in stops at tint = 1
CONTRAST_GAIN = 0.60  # mid-grey slope becomes 1 + 0.6 at contrast = 1
SHADOW_HIGHLIGHT_AMOUNT = 0.09  # peak shift (encoded units) at slider = 1
BLACK_WHITE_AMOUNT = 0.15  # end-point shift (encoded units) at slider = 1
HUE_DEGREES_PER_UNIT = 60.0  # hue slider range +-0.5 -> +-30 degrees

# Hue-band centres on the RGB hue circle (red = 0, green = 120, blue = 240).
BAND_CENTRES_DEG = (0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0)

_SQRT3 = math.sqrt(3.0)
_BUMP_PEAK = 27.0 / 256.0  # max of L(1-L)^3 on [0, 1], reached at L = 0.25


def _band_sigmas_deg(factor: float = 0.45) -> tuple[float, ...]:
    """Each band is as wide as its spacing to the neighbouring bands."""
    n = len(BAND_CENTRES_DEG)
    out = []
    for i, c in enumerate(BAND_CENTRES_DEG):
        prev_gap = (c - BAND_CENTRES_DEG[i - 1]) % 360.0
        next_gap = (BAND_CENTRES_DEG[(i + 1) % n] - c) % 360.0
        out.append(factor * 0.5 * (prev_gap + next_gap))
    return tuple(out)


BAND_SIGMAS_DEG = _band_sigmas_deg()


# ---------------------------------------------------------------------------
# Stages. Images are (B, 3, H, W); slider arguments are (B,) or (B, 8).
# ---------------------------------------------------------------------------
def white_balance(linear: Tensor, temperature: Tensor, tint: Tensor) -> Tensor:
    """Warm/cool and magenta/green as per-channel gains in linear RGB.

    Gains are normalised so a neutral grey keeps its luminance; white balance
    therefore changes colour only and stays separable from exposure."""
    stops = torch.stack([TEMP_STOPS * temperature, -TINT_STOPS * tint, -TEMP_STOPS * temperature], dim=-1)
    gains = torch.pow(2.0, stops)  # (B, 3)
    w = torch.tensor(LUMA_WEIGHTS, dtype=linear.dtype, device=linear.device)
    gains = gains / (gains * w).sum(-1, keepdim=True)
    return linear * gains[:, :, None, None]


def exposure(linear: Tensor, ev: Tensor) -> Tensor:
    return linear * torch.pow(2.0, ev)[:, None, None, None]


def tone_curve(
    lum: Tensor,
    contrast: Tensor,
    highlights: Tensor,
    shadows: Tensor,
    whites: Tensor,
    blacks: Tensor,
) -> Tensor:
    """Map display luminance through the five tone sliders.

    Three monotone steps are composed, so the full curve is monotone for every
    slider combination (no tone inversions):

      a. shadows / highlights  bumps centred on L = 0.25 and L = 0.75
      b. contrast              sine S-curve pivoting on L = 0.5
      c. blacks / whites       end-point shifts concentrated at L = 0 and 1
    """
    lc = lum.clamp(0.0, 1.0)
    shadow_mask = lc * (1 - lc) ** 3 / _BUMP_PEAK
    highlight_mask = lc**3 * (1 - lc) / _BUMP_PEAK
    lum = lum + SHADOW_HIGHLIGHT_AMOUNT * (shadows * shadow_mask + highlights * highlight_mask)

    lum = lum - contrast * CONTRAST_GAIN * torch.sin(2 * math.pi * lum.clamp(0.0, 1.0)) / (2 * math.pi)

    lc = lum.clamp(0.0, 1.0)
    return lum + BLACK_WHITE_AMOUNT * (blacks * (1 - lc) ** 4 + whites * lc**4)


def tone(
    srgb: Tensor,
    contrast: Tensor,
    highlights: Tensor,
    shadows: Tensor,
    whites: Tensor,
    blacks: Tensor,
) -> Tensor:
    """Apply the tone curve to luminance and move all three channels by the
    same amount, so tone edits change lightness without shifting hue."""
    lum = luma(srgb)
    v = lambda p: p[:, None, None]  # noqa: E731
    new_lum = tone_curve(lum, v(contrast), v(highlights), v(shadows), v(whites), v(blacks))
    return srgb + (new_lum - lum).unsqueeze(-3)


def _to_opponent(rgb: Tensor) -> tuple[Tensor, Tensor]:
    """Chroma plane of the RGB hue circle: angle = hue, radius = chroma."""
    r, g, b = rgb.unbind(-3)
    return r - 0.5 * (g + b), (_SQRT3 / 2) * (g - b)


def _from_opponent(alpha: Tensor, beta: Tensor, lum: Tensor) -> Tensor:
    """Rebuild RGB from chroma coordinates at a given luminance."""
    chroma = torch.stack([(2.0 / 3.0) * alpha, -alpha / 3.0 + beta / _SQRT3, -alpha / 3.0 - beta / _SQRT3], dim=-3)
    return chroma + (lum - luma(chroma)).unsqueeze(-3)


def hue_band_weights(alpha: Tensor, beta: Tensor) -> Tensor:
    """Soft membership of each pixel in the 8 hue bands.

    (B, H, W) chroma coordinates -> (B, 8, H, W), summing to 1 over the bands.
    Uses the von Mises kernel exp(k (cos d - 1)), the circular form of a
    Gaussian, so no hue wrap-around handling and no atan2 are needed."""
    centres = torch.deg2rad(torch.tensor(BAND_CENTRES_DEG, dtype=alpha.dtype, device=alpha.device))
    sigmas = torch.deg2rad(torch.tensor(BAND_SIGMAS_DEG, dtype=alpha.dtype, device=alpha.device))
    kappa = (1.0 / sigmas**2)[None, :, None, None]
    radius = torch.sqrt(alpha**2 + beta**2 + 1e-8)
    cos_h, sin_h = (alpha / radius).unsqueeze(1), (beta / radius).unsqueeze(1)
    cos_d = cos_h * torch.cos(centres)[None, :, None, None] + sin_h * torch.sin(centres)[None, :, None, None]
    w = torch.exp(kappa * (cos_d - 1.0))
    return w / w.sum(dim=1, keepdim=True)


def hsl(srgb: Tensor, hue: Tensor, sat: Tensor) -> Tensor:
    """Per-band hue rotation and saturation scale, luminance preserved.

    hue, sat: (B, 8). A band's saturation of -1 turns that band grey."""
    lum = luma(srgb)
    alpha, beta = _to_opponent(srgb)
    w = hue_band_weights(alpha, beta)
    angle = (w * hue[:, :, None, None]).sum(1) * math.radians(HUE_DEGREES_PER_UNIT)
    gain = 1.0 + (w * sat[:, :, None, None]).sum(1)
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    return _from_opponent(gain * (alpha * cos_a - beta * sin_a), gain * (alpha * sin_a + beta * cos_a), lum)


def saturation_vibrance(srgb: Tensor, saturation: Tensor, vibrance: Tensor) -> Tensor:
    """Global chroma scale. Vibrance acts fully on dull pixels and fades out as
    a pixel approaches full chroma, so already-vivid colours are protected."""
    lum = luma(srgb)
    alpha, beta = _to_opponent(srgb)
    chroma = torch.sqrt(alpha**2 + beta**2 + 1e-8).clamp(0.0, 1.0)
    gain = (1.0 + saturation[:, None, None]) * (1.0 + vibrance[:, None, None] * (1.0 - chroma))
    return _from_opponent(gain * alpha, gain * beta, lum)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def render(linear: Tensor, theta: Tensor | None = None) -> Tensor:
    """E(I; theta): apply the 26 sliders to a scene-linear image."""
    single = linear.dim() == 3
    if single:
        linear = linear.unsqueeze(0)
    if theta is None:
        theta = linear.new_zeros(linear.shape[0], S.NUM_SLIDERS)
    if theta.dim() == 1:
        theta = theta.unsqueeze(0)
    if theta.shape[-1] != S.NUM_SLIDERS:
        raise ValueError(f"theta must have {S.NUM_SLIDERS} values, got {theta.shape[-1]}")
    theta = theta.to(linear.dtype).expand(linear.shape[0], -1)
    t = lambda name: theta[:, S.INDEX[name]]  # noqa: E731

    x = white_balance(linear, t("temperature"), t("tint"))
    x = exposure(x, t("exposure"))
    x = linear_to_srgb(x)
    x = tone(x, t("contrast"), t("highlights"), t("shadows"), t("whites"), t("blacks"))
    x = hsl(x, theta[:, S.HUE], theta[:, S.SAT])
    x = saturation_vibrance(x, t("saturation"), t("vibrance"))
    x = x.clamp(0.0, 1.0)
    return x.squeeze(0) if single else x


def neutral_render(linear: Tensor) -> Tensor:
    """The unedited photo: E(I; 0)."""
    return linear_to_srgb(linear).clamp(0.0, 1.0)


class EditPipeline(nn.Module):
    """``render`` as a module, for use inside a model graph. No parameters."""

    def forward(self, linear: Tensor, theta: Tensor | None = None) -> Tensor:
        return render(linear, theta)
