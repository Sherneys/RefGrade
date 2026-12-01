import torch

from refgrade.losses import histogram_distance, soft_histogram, style_loss, style_stats
from refgrade.pipeline import neutral_render, render
from refgrade import sliders as S


def test_soft_histogram_is_a_distribution_centred_on_the_data():
    x = torch.full((2, 500), 0.25)
    h = soft_histogram(x, 33, 0.0, 1.0)
    assert torch.allclose(h.sum(-1), torch.ones(2), atol=1e-5)
    assert h.argmax(-1).tolist() == [8, 8]


def test_emd_grows_with_the_shift_even_without_overlap():
    base = soft_histogram(torch.full((1, 100), 0.1), 32, 0.0, 1.0)
    near = soft_histogram(torch.full((1, 100), 0.5), 32, 0.0, 1.0)
    far = soft_histogram(torch.full((1, 100), 0.9), 32, 0.0, 1.0)
    assert histogram_distance(base, far) > histogram_distance(base, near) > 0
    # plain L1 saturates: it cannot tell "near" from "far"
    assert torch.allclose(histogram_distance(base, far, "l1"), histogram_distance(base, near, "l1"), atol=1e-4)


def test_style_loss_is_zero_for_the_same_look_and_grows_with_the_edit(photos):
    base = style_stats(neutral_render(photos))
    assert style_loss(base, base).abs().max() < 1e-6
    small = style_loss(style_stats(render(photos, S.from_dict({"exposure": 0.3}))), base)
    large = style_loss(style_stats(render(photos, S.from_dict({"exposure": 1.2}))), base)
    assert (large > small).all() and (small > 0).all()


def test_style_loss_gradient_points_towards_the_reference(photos):
    target = style_stats(render(photos, S.from_dict({"exposure": 0.8, "temperature": 0.5})))
    theta = torch.zeros(4, 26, requires_grad=True)
    style_loss(style_stats(render(photos, theta)), target).sum().backward()
    assert (theta.grad[:, S.INDEX["exposure"]] < 0).all()  # descending raises exposure
    assert (theta.grad[:, S.INDEX["temperature"]] < 0).all()
