import numpy as np
import torch
from skimage import color as skcolor

from refgrade.color import delta_e_2000, lab_to_srgb, linear_to_srgb, srgb_to_lab, srgb_to_linear


def test_srgb_transfer_roundtrip():
    x = torch.linspace(0, 1, 1001)
    assert torch.allclose(srgb_to_linear(linear_to_srgb(x)), x, atol=1e-5)
    assert torch.allclose(linear_to_srgb(torch.tensor([0.0, 1.0])), torch.tensor([0.0, 1.0]), atol=1e-6)


def test_lab_matches_skimage():
    rgb = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(0))
    ours = srgb_to_lab(rgb).permute(1, 2, 0).numpy()
    theirs = skcolor.rgb2lab(rgb.permute(1, 2, 0).numpy().astype(np.float64))
    assert np.abs(ours - theirs).max() < 0.15


def test_lab_roundtrip():
    rgb = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(lab_to_srgb(srgb_to_lab(rgb)), rgb, atol=2e-4)


def test_delta_e_2000_matches_skimage():
    g = torch.Generator().manual_seed(2)
    a, b = torch.rand(3, 32, 32, generator=g), torch.rand(3, 32, 32, generator=g)
    lab_a, lab_b = srgb_to_lab(a), srgb_to_lab(b)
    ours = delta_e_2000(lab_a, lab_b).numpy()
    theirs = skcolor.deltaE_ciede2000(lab_a.permute(1, 2, 0).numpy().astype(np.float64), lab_b.permute(1, 2, 0).numpy().astype(np.float64))
    assert np.abs(ours - theirs).max() < 1e-2
    assert float(delta_e_2000(lab_a, lab_a).max()) < 1e-3


def test_gradients_are_finite_at_black():
    x = torch.zeros(1, 3, 4, 4, requires_grad=True)
    srgb_to_lab(linear_to_srgb(x)).sum().backward()
    assert torch.isfinite(x.grad).all()
