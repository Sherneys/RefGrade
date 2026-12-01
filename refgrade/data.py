"""Datasets.

``PhotoStore``          a folder of photos as scene-linear tensors
``make_splits``         train / val / test split by photo
``SyntheticTriplets``   (source A, other photo B, random theta); rendering the
                        triplet (R = E(B; theta), target = E(A; theta)) is done
                        on the training device by ``render_triplets``
``ExpertPairs``         T2: reference = expert edit of photo B, ground truth =
                        expert edit of photo A
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from . import sliders as S
from .io import IMAGE_EXTENSIONS, RAW_EXTENSIONS, load_linear, load_srgb
from .pipeline import neutral_render, render
from .preprocess import add_sensor_noise, pyramid_downsample, random_noise_levels


class PhotoStore:
    """Photos in a directory, addressed by name (file stem).

    Works on the 512 px cache written by ``scripts/prepare_fivek.py``
    (``*.npy``, linear float16, H x W x 3) and equally on a plain folder of
    JPEG/PNG/RAW files, which lets every script run on any images."""

    def __init__(self, root: str | Path, max_side: int | None = 512):
        self.root = Path(root)
        self.max_side = max_side
        extensions = {".npy"} | IMAGE_EXTENSIONS | RAW_EXTENSIONS
        self.paths = {p.stem: p for p in sorted(self.root.iterdir()) if p.suffix.lower() in extensions}
        if not self.paths:
            raise FileNotFoundError(f"no photos found in {self.root}")
        self.names = sorted(self.paths)

    def __len__(self) -> int:
        return len(self.names)

    def load(self, name: str) -> Tensor:
        image = load_linear(self.paths[name])
        if self.max_side and max(image.shape[-2:]) > self.max_side:
            image = pyramid_downsample(image, self.max_side)
        return image


def make_splits(names: list[str], n_val: int = 500, n_test: int = 500, seed: int = 0) -> dict[str, list[str]]:
    """Shuffle once with a fixed seed and split by photo, so no photo appears
    in two splits. Small folders fall back to an 80/10/10 split."""
    names = sorted(names)
    random.Random(seed).shuffle(names)
    if len(names) < 4 * (n_val + n_test):
        n_val = n_test = max(2, len(names) // 10)
    return {
        "train": sorted(names[: len(names) - n_val - n_test]),
        "val": sorted(names[len(names) - n_val - n_test : len(names) - n_test]),
        "test": sorted(names[len(names) - n_test :]),
    }


def load_or_make_splits(root: str | Path, names: list[str], **kwargs) -> dict[str, list[str]]:
    """Read ``splits.json`` next to the data, creating it on first use so every
    script and every team member evaluates on exactly the same photos."""
    path = Path(root) / "splits.json"
    if path.exists():
        return json.loads(path.read_text())
    splits = make_splits(names, **kwargs)
    path.write_text(json.dumps(splits, indent=1))
    return splits


def _random_view(image: Tensor, size: int, augment: bool) -> Tensor:
    """Augmentation: random crop (50-100 % of the area) and horizontal flip,
    then resize to ``size x size``."""
    if augment:
        _, h, w = image.shape
        scale = random.uniform(0.5, 1.0) ** 0.5
        ch, cw = max(8, int(h * scale)), max(8, int(w * scale))
        top, left = random.randint(0, h - ch), random.randint(0, w - cw)
        image = image[:, top : top + ch, left : left + cw]
        if random.random() < 0.5:
            image = image.flip(-1)
    return F.interpolate(image[None], size=(size, size), mode="bilinear", antialias=True, align_corners=False)[0]


class SyntheticTriplets(Dataset):
    """Edits with known sliders.

    Triplet ``i`` always pairs the same source photo with the same partner
    photo and the same theta (seeded by ``i``), so the dataset is a fixed set
    of ``len(names) * per_photo`` triplets; only the crop/flip changes between
    epochs when ``augment`` is on."""

    def __init__(
        self,
        store: PhotoStore,
        names: list[str],
        per_photo: int = 20,
        size: int = 256,
        augment: bool = False,
        seed: int = 0,
        p_active: float = 0.5,
    ):
        if len(names) < 2:
            raise ValueError("need at least two photos to build cross-scene triplets")
        self.store, self.names = store, list(names)
        self.per_photo, self.size, self.augment = per_photo, size, augment
        self.seed, self.p_active = seed, p_active

    def __len__(self) -> int:
        return len(self.names) * self.per_photo

    def __getitem__(self, i: int) -> dict:
        a = i // self.per_photo
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        b = int(torch.randint(len(self.names) - 1, (1,), generator=g))
        b = b + 1 if b >= a else b  # any photo except a
        theta = S.sample_theta(1, self.p_active, generator=g)[0]
        return {
            "source": _random_view(self.store.load(self.names[a]), self.size, self.augment),
            "other": _random_view(self.store.load(self.names[b]), self.size, self.augment),
            "theta": theta,
        }


def render_triplets(batch: dict, device, noise: bool = False) -> dict:
    """Turn a ``SyntheticTriplets`` batch into model inputs and targets.

        source     E(A; 0)          neutral render of the user's photo
        reference  E(B; theta)      another scene carrying the look
        target     E(A; theta)      what the source should become
        linear     A                scene-linear source, for the image loss

    With ``noise`` (training only) Poisson-Gaussian sensor noise is added to
    B before the edit, as it would be in a real noisy reference."""
    a = batch["source"].to(device)
    b = batch["other"].to(device)
    theta = batch["theta"].to(device)
    with torch.no_grad():
        if noise:
            shot, read = random_noise_levels(b.shape[0])
            b = add_sensor_noise(b, shot.to(device), read.to(device))
        return {
            "linear": a,
            "source": neutral_render(a),
            "reference": render(b, theta),
            "target": render(a, theta),
            "theta": theta,
        }


class ExpertPairs(Dataset):
    """T2 test set from MIT-Adobe FiveK.

    The reference is the expert's edit of a *different* photo B and the ground
    truth is the same expert's edit of photo A. There are no true sliders."""

    def __init__(self, raw: PhotoStore, expert_root: str | Path, names: list[str], seed: int = 0):
        self.raw = raw
        self.expert = {p.stem: p for p in Path(expert_root).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
        self.names = [n for n in names if n in self.expert and n in raw.paths]
        if len(self.names) < 2:
            raise FileNotFoundError(f"need expert edits for at least two test photos in {expert_root}")
        order = list(range(len(self.names)))
        random.Random(seed).shuffle(order)
        # pair each photo with the next one in a shuffled cycle: B != A always
        self.partner = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> dict:
        name_a, name_b = self.names[i], self.names[self.partner[i]]
        return {
            "name": name_a,
            "linear": self.raw.load(name_a),
            "reference": load_srgb(self.expert[name_b]),
            "target": load_srgb(self.expert[name_a]),
        }
