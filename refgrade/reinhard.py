"""B0 -- Reinhard colour transfer (classical baseline).

Shift and scale each Lab channel of the source so its mean and standard
deviation equal the reference's. Fast and training-free, but it returns
pixels only: there are no slider values to read, reuse or export.

Reinhard et al., "Color Transfer between Images", IEEE CG&A 2001 (the paper
uses the l-alpha-beta space; CIE Lab is the usual modern substitute).
"""

from __future__ import annotations

from torch import Tensor

from .color import lab_to_srgb, srgb_to_lab


def reinhard_transfer(source_srgb: Tensor, reference_srgb: Tensor, eps: float = 1e-6) -> Tensor:
    """(B, 3, H, W) source and (B, 3, H', W') reference in sRGB -> sRGB."""
    src = srgb_to_lab(source_srgb)
    ref = srgb_to_lab(reference_srgb)
    dims = (-2, -1)
    src_mean, src_std = src.mean(dims, keepdim=True), src.std(dims, keepdim=True)
    ref_mean, ref_std = ref.mean(dims, keepdim=True), ref.std(dims, keepdim=True)
    out = (src - src_mean) / (src_std + eps) * ref_std + ref_mean
    return lab_to_srgb(out).clamp(0.0, 1.0)
