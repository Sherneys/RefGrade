"""Reading and writing images.

Everything inside RefGrade works on scene-linear RGB, so ordinary files
(JPEG, PNG, ...) are linearised on load and RAW files are demosaiced straight
to linear light.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

from .color import srgb_to_linear

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def decode_raw(source) -> Tensor:
    """Demosaic a RAW file (path or file-like) to scene-linear sRGB primaries.

    Camera white balance is applied; auto-brightening and the display gamma
    are switched off, so the result is proportional to captured light."""
    try:
        import rawpy
    except ImportError as exc:  # pragma: no cover
        raise ImportError("RAW decoding needs rawpy: install with `uv sync --extra fivek`") from exc
    with rawpy.imread(source) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            use_camera_wb=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.sRGB,
        )
    return torch.from_numpy(rgb.astype(np.float32) / 65535.0).permute(2, 0, 1).contiguous()


def pil_to_srgb(image: Image.Image) -> Tensor:
    """PIL image -> (3, H, W) sRGB float tensor, honouring EXIF rotation."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def load_srgb(path: str | Path) -> Tensor:
    """Load a display-referred image as (3, H, W) sRGB in [0, 1]."""
    with Image.open(path) as image:
        return pil_to_srgb(image)


def load_linear(path: str | Path) -> Tensor:
    """Load any supported photo as (3, H, W) scene-linear RGB."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        return decode_raw(str(path))
    if path.suffix.lower() == ".npy":  # cache written by scripts/prepare_fivek.py
        return torch.from_numpy(np.load(path).astype(np.float32)).permute(2, 0, 1).contiguous()
    return srgb_to_linear(load_srgb(path))


def to_uint8(srgb: Tensor) -> np.ndarray:
    """(3, H, W) sRGB tensor -> (H, W, 3) uint8 array."""
    return (srgb.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def save_srgb(srgb: Tensor, path: str | Path, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(srgb)).save(path, quality=quality)
