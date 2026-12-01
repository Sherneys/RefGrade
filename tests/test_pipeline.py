import itertools

import pytest
import torch

from refgrade import sliders as S
from refgrade.color import linear_to_srgb, luma
from refgrade.pipeline import hue_band_weights, neutral_render, render, tone_curve


def one(name: str, value: float) -> torch.Tensor:
    return S.from_dict({name: value})


def test_zero_sliders_is_the_neutral_render(photos):
    assert torch.allclose(render(photos, torch.zeros(26)), neutral_render(photos), atol=1e-5)
    assert torch.allclose(render(photos), linear_to_srgb(photos).clamp(0, 1), atol=1e-5)


def test_output_range_and_shapes(photos):
    theta = S.sample_theta(4, generator=torch.Generator().manual_seed(0))
    out = render(photos, theta)
    assert out.shape == photos.shape and out.min() >= 0 and out.max() <= 1
    assert torch.allclose(render(photos[0], theta[0]), out[0], atol=1e-6)  # unbatched call


def test_every_slider_changes_the_image_in_both_directions(photos):
    base = neutral_render(photos)
    for s in S.SLIDERS:
        up = render(photos, one(s.name, s.limit))
        down = render(photos, one(s.name, -s.limit))
        assert (up - base).abs().mean() > 1e-4, s.name
        assert (down - base).abs().mean() > 1e-4, s.name
        assert (up - down).abs().mean() > 1e-4, s.name


def test_slider_directions(photos):
    base = neutral_render(photos)
    mean = lambda x: x.mean().item()  # noqa: E731
    assert mean(luma(render(photos, one("exposure", 1.0)))) > mean(luma(base)) > mean(luma(render(photos, one("exposure", -1.0))))
    warm = render(photos, one("temperature", 1.0))
    assert mean(warm[:, 0]) > mean(base[:, 0]) and mean(warm[:, 2]) < mean(base[:, 2])
    magenta = render(photos, one("tint", 1.0))
    assert mean(magenta[:, 1]) < mean(base[:, 1])
    assert luma(render(photos, one("contrast", 1.0))).std() > luma(base).std() > luma(render(photos, one("contrast", -1.0))).std()
    black = torch.zeros(1, 3, 2, 2)
    assert render(black, one("blacks", 1.0)).min() > 0.1  # lifted black point: black becomes dark grey
    assert render(black + 1, one("whites", -1.0)).max() < 0.9  # lowered white point
    for name in ("shadows", "highlights", "whites", "blacks"):
        assert mean(luma(render(photos, one(name, 1.0)))) > mean(luma(base)) > mean(luma(render(photos, one(name, -1.0)))), name


def test_saturation_minus_one_is_greyscale_and_keeps_luminance(photos):
    grey = render(photos, one("saturation", -1.0))
    assert (grey.max(1).values - grey.min(1).values).max() < 1e-4
    assert torch.allclose(luma(grey), luma(neutral_render(photos)), atol=1e-4)


def test_exposure_doubles_linear_light():
    grey = torch.full((1, 3, 4, 4), 0.1)
    assert torch.allclose(render(grey, one("exposure", 1.0)), linear_to_srgb(grey * 2), atol=1e-5)


def test_white_balance_keeps_grey_luminance():
    grey = torch.full((1, 3, 4, 4), 0.2)
    for name in ("temperature", "tint"):
        from refgrade.pipeline import white_balance

        theta = one(name, 1.0)[None]
        out = white_balance(grey, theta[:, S.INDEX["temperature"]], theta[:, S.INDEX["tint"]])
        assert torch.allclose(luma(out), luma(grey), atol=1e-6)
        assert (out[:, 0] - out[:, 1]).abs().max() > 0.01  # but it is no longer neutral


def test_tone_curve_is_monotone_for_every_corner():
    lum = torch.linspace(0, 1, 2001)
    for corner in itertools.product([-1.0, 0.0, 1.0], repeat=5):
        curve = tone_curve(lum, *[torch.tensor(v) for v in corner])
        assert (curve[1:] - curve[:-1]).min() > 0, corner
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        curve = tone_curve(lum, *(torch.rand(5, generator=g) * 2 - 1))
        assert (curve[1:] - curve[:-1]).min() > 0


def test_tone_curve_identity_and_fixed_points():
    lum = torch.linspace(0, 1, 101)
    zero = torch.tensor(0.0)
    assert torch.allclose(tone_curve(lum, zero, zero, zero, zero, zero), lum)
    contrast = tone_curve(lum, torch.tensor(1.0), zero, zero, zero, zero)
    assert torch.allclose(contrast[[0, 50, 100]], lum[[0, 50, 100]], atol=1e-6)  # S-curve pins black, mid-grey, white


def test_hue_bands_pick_the_named_colours():
    # pure red, yellow, green, cyan, blue, magenta
    rgb = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]], dtype=torch.float32)
    alpha = rgb[:, 0] - 0.5 * (rgb[:, 1] + rgb[:, 2])
    beta = (3**0.5 / 2) * (rgb[:, 1] - rgb[:, 2])
    w = hue_band_weights(alpha.view(1, 1, 6), beta.view(1, 1, 6))[0, :, 0]  # (8 bands, 6 colours)
    assert torch.allclose(w.sum(0), torch.ones(6), atol=1e-5)
    expected = [S.HSL_BANDS.index(b) for b in ("red", "yellow", "green", "aqua", "blue", "magenta")]
    assert w.argmax(0).tolist() == expected


def test_band_sliders_are_local_in_hue():
    blue = torch.tensor([0.02, 0.05, 0.6]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    base = neutral_render(blue)
    assert (render(blue, one("sat_orange", -1.0)) - base).abs().max() < 1e-3  # orange slider ignores blue
    assert (render(blue, one("sat_blue", -1.0)) - base).abs().max() > 0.05


def test_gradients_reach_every_slider(photos):
    theta = torch.zeros(4, 26, requires_grad=True)
    out = render(photos, theta)
    (out.mean() + out.std() + (out[:, 0] - out[:, 2]).abs().mean()).backward()
    assert torch.isfinite(theta.grad).all()
    assert (theta.grad.abs().sum(0) > 0).all()


@pytest.mark.parametrize("seed", range(3))
def test_gradients_finite_at_random_theta(photos, seed):
    theta = S.sample_theta(4, generator=torch.Generator().manual_seed(seed)).requires_grad_(True)
    render(photos, theta).sum().backward()
    assert torch.isfinite(theta.grad).all()
