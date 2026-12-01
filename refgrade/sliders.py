"""The 26 sliders: names, groups, ranges, sampling and Lightroom formatting.

A slider vector ``theta`` always has shape ``(..., 26)`` and is stored in the
natural units of the proposal: exposure in EV, everything else normalised.

    index  slider                     range
    0      exposure                   +-1.5 EV
    1-2    temperature, tint          +-1
    3-7    contrast, highlights,
           shadows, whites, blacks    +-1
    8-9    saturation, vibrance       +-1
    10-17  hue  x 8 bands             +-0.5
    18-25  sat  x 8 bands             +-1
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

HSL_BANDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")


@dataclass(frozen=True)
class Slider:
    name: str
    group: str
    limit: float  # values live in [-limit, +limit]
    lr_scale: float  # value * lr_scale = the number shown in Lightroom
    unit: str = ""


SLIDERS: tuple[Slider, ...] = (
    Slider("exposure", "light", 1.5, 1.0, "EV"),
    Slider("temperature", "white_balance", 1.0, 100.0),
    Slider("tint", "white_balance", 1.0, 100.0),
    Slider("contrast", "tone", 1.0, 100.0),
    Slider("highlights", "tone", 1.0, 100.0),
    Slider("shadows", "tone", 1.0, 100.0),
    Slider("whites", "tone", 1.0, 100.0),
    Slider("blacks", "tone", 1.0, 100.0),
    Slider("saturation", "colour", 1.0, 100.0),
    Slider("vibrance", "colour", 1.0, 100.0),
    *(Slider(f"hue_{b}", "hsl_hue", 0.5, 200.0) for b in HSL_BANDS),
    *(Slider(f"sat_{b}", "hsl_sat", 1.0, 100.0) for b in HSL_BANDS),
)

NUM_SLIDERS = len(SLIDERS)
NAMES: tuple[str, ...] = tuple(s.name for s in SLIDERS)
INDEX: dict[str, int] = {name: i for i, name in enumerate(NAMES)}
GROUPS: dict[str, list[int]] = {}
for _i, _s in enumerate(SLIDERS):
    GROUPS.setdefault(_s.group, []).append(_i)

HUE = slice(INDEX["hue_red"], INDEX["hue_magenta"] + 1)
SAT = slice(INDEX["sat_red"], INDEX["sat_magenta"] + 1)

assert NUM_SLIDERS == 26


def limits(device=None, dtype=torch.float32) -> Tensor:
    """Per-slider half-range, shape (26,)."""
    return torch.tensor([s.limit for s in SLIDERS], device=device, dtype=dtype)


def normalise(theta: Tensor) -> Tensor:
    """Map theta to [-1, 1] per slider, so sliders are comparable."""
    return theta / limits(theta.device, theta.dtype)


def denormalise(unit: Tensor) -> Tensor:
    return unit * limits(unit.device, unit.dtype)


def clamp(theta: Tensor) -> Tensor:
    lim = limits(theta.device, theta.dtype)
    return torch.minimum(torch.maximum(theta, -lim), lim)


def sample_theta(
    n: int,
    p_active: float = 0.5,
    generator: torch.Generator | None = None,
    device=None,
) -> Tensor:
    """Sparse, preset-like edits: each slider is active with probability
    ``p_active`` and, if active, uniform over its range. Returns (n, 26)."""
    value = torch.rand(n, NUM_SLIDERS, generator=generator) * 2 - 1
    active = torch.rand(n, NUM_SLIDERS, generator=generator) < p_active
    return (value * active * limits()).to(device)


def to_dict(theta: Tensor) -> dict[str, float]:
    theta = theta.detach().flatten().cpu()
    if theta.numel() != NUM_SLIDERS:
        raise ValueError(f"expected {NUM_SLIDERS} slider values, got {theta.numel()}")
    return {name: float(v) for name, v in zip(NAMES, theta)}


def from_dict(values: dict[str, float]) -> Tensor:
    unknown = set(values) - set(NAMES)
    if unknown:
        raise KeyError(f"unknown sliders: {sorted(unknown)}")
    theta = torch.zeros(NUM_SLIDERS)
    for name, v in values.items():
        theta[INDEX[name]] = float(v)
    return theta


def to_lightroom(theta: Tensor) -> dict[str, float]:
    """Slider values as the numbers a Lightroom user would type in:
    exposure in EV (2 decimals), everything else an integer in -100..100."""
    out: dict[str, float] = {}
    for s, v in zip(SLIDERS, theta.detach().flatten().cpu().tolist()):
        v = max(-s.limit, min(s.limit, v))
        out[s.name] = round(v, 2) if s.name == "exposure" else int(round(v * s.lr_scale))
    return out


def label(name: str) -> str:
    """Display name, e.g. ``sat_orange`` -> ``Orange sat.``"""
    if name.startswith("hue_") or name.startswith("sat_"):
        kind, band = name.split("_")
        return f"{band.capitalize()} {'hue' if kind == 'hue' else 'sat.'}"
    return name.capitalize()


def format_table(theta: Tensor, hide_zero: bool = True) -> str:
    """Human-readable slider list, e.g. ``Exposure  +0.35 EV``."""
    rows = []
    for s, v in zip(SLIDERS, to_lightroom(theta).values()):
        if hide_zero and v == 0:
            continue
        text = f"{v:+.2f} EV" if s.name == "exposure" else f"{v:+d}"
        rows.append(f"{label(s.name):<14}{text:>9}")
    return "\n".join(rows) if rows else "(no change)"
