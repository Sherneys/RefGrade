"""Evaluation metrics.

    dE00    CIEDE2000 colour difference, mean over pixels   lower is better
    PSNR    peak signal-to-noise ratio on sRGB              higher is better
    SSIM    structural similarity                           higher is better
    LPIPS   learned perceptual distance (AlexNet)           lower is better
    theta-MAE  mean absolute slider error, normalised       lower is better
               (synthetic test set only, where theta is known)
"""

from __future__ import annotations

import math

import torch
from skimage.metrics import structural_similarity
from torch import Tensor

from . import sliders as S
from .color import delta_e_2000, srgb_to_lab

_lpips_model = None


def mean_delta_e(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    """(B, 3, H, W) x 2 -> (B,)"""
    return delta_e_2000(srgb_to_lab(pred_srgb), srgb_to_lab(target_srgb)).mean(dim=(-2, -1))


def delta_e_map(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    """Per-pixel dE00, for the error-map figures. (3, H, W) x 2 -> (H, W)"""
    return delta_e_2000(srgb_to_lab(pred_srgb), srgb_to_lab(target_srgb))


def psnr(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    mse = ((pred_srgb - target_srgb) ** 2).mean(dim=(-3, -2, -1)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def ssim(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    """Mean SSIM over the colour channels (scikit-image reference
    implementation, Gaussian window as in the original paper)."""
    if pred_srgb.dim() == 3:
        pred_srgb, target_srgb = pred_srgb[None], target_srgb[None]
    values = []
    for p, t in zip(pred_srgb.detach().cpu(), target_srgb.detach().cpu()):
        values.append(
            structural_similarity(
                p.permute(1, 2, 0).numpy(),
                t.permute(1, 2, 0).numpy(),
                channel_axis=-1,
                data_range=1.0,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
    return torch.tensor(values)


def lpips_distance(pred_srgb: Tensor, target_srgb: Tensor) -> Tensor:
    """LPIPS (AlexNet). Returns NaN if the optional ``lpips`` package or its
    weights are unavailable, so the rest of an evaluation still completes."""
    global _lpips_model
    if pred_srgb.dim() == 3:
        pred_srgb, target_srgb = pred_srgb[None], target_srgb[None]
    try:
        if _lpips_model is None:
            import lpips

            _lpips_model = lpips.LPIPS(net="alex", verbose=False).eval()
        model = _lpips_model.to(pred_srgb.device)
        with torch.no_grad():
            return model(pred_srgb * 2 - 1, target_srgb * 2 - 1).flatten()
    except Exception as exc:  # missing package or no network for the weights
        if _lpips_model is None:
            print(f"[metrics] LPIPS unavailable ({type(exc).__name__}: {exc}); reporting NaN")
        return torch.full((pred_srgb.shape[0],), math.nan)


def theta_abs_error(pred: Tensor, target: Tensor) -> Tensor:
    """Absolute error per slider in normalised units. (..., 26)"""
    return (S.normalise(pred) - S.normalise(target)).abs()


def image_metrics(pred_srgb: Tensor, target_srgb: Tensor, with_lpips: bool = True) -> dict[str, Tensor]:
    """All image metrics for a batch; each value has shape (B,)."""
    out = {
        "dE00": mean_delta_e(pred_srgb, target_srgb).cpu(),
        "PSNR": psnr(pred_srgb, target_srgb).cpu(),
        "SSIM": ssim(pred_srgb, target_srgb),
    }
    if with_lpips:
        out["LPIPS"] = lpips_distance(pred_srgb, target_srgb).cpu()
    return out
