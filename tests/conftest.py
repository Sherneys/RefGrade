import pytest
import torch
from skimage import data

from refgrade.color import srgb_to_linear
from refgrade.preprocess import resize_square


def _sample(array, size=96):
    srgb = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    return srgb_to_linear(resize_square(srgb, size))


@pytest.fixture(scope="session")
def photos() -> torch.Tensor:
    """Four real photos bundled with scikit-image, scene-linear, (4, 3, 96, 96)."""
    return torch.stack([_sample(a) for a in (data.astronaut(), data.chelsea(), data.coffee(), data.rocket())])
