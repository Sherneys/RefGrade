import torch

from refgrade import sliders as S
from refgrade.api import apply, grade
from refgrade.metrics import mean_delta_e
from refgrade.model import RefGradeNet, load_model, save_checkpoint
from refgrade.optimize import M1Config, estimate_theta
from refgrade.pipeline import neutral_render, render
from refgrade.reinhard import reinhard_transfer
from refgrade.color import srgb_to_lab

EDIT = S.from_dict({"exposure": 0.6, "temperature": 0.4, "contrast": 0.3, "saturation": -0.3})


def test_reinhard_matches_lab_mean_and_std():
    # mid-tone, low-chroma images stay inside the sRGB gamut, where the
    # transfer is exact; harsher looks get clipped at the gamut edge
    g = torch.Generator().manual_seed(0)
    source = 0.35 + 0.3 * torch.rand(2, 3, 32, 32, generator=g)
    reference = 0.45 + 0.2 * torch.rand(2, 3, 24, 40, generator=g) * torch.tensor([1.0, 0.8, 0.6]).view(1, 3, 1, 1)
    out = srgb_to_lab(reinhard_transfer(source, reference))
    ref = srgb_to_lab(reference)
    assert (out.mean((-2, -1)) - ref.mean((-2, -1))).abs().max() < 0.05
    assert (out.std((-2, -1)) - ref.std((-2, -1))).abs().max() < 0.05


def test_m1_recovers_a_known_edit_of_the_same_scene(photos):
    target = render(photos, EDIT)
    theta, info = estimate_theta(photos, target, M1Config(steps=150, size=64, l1=2e-3))
    before = mean_delta_e(neutral_render(photos), target)
    after = mean_delta_e(render(photos, theta), target)
    assert (after < 0.25 * before).all(), (before, after)
    assert (theta.abs() <= S.limits() + 1e-6).all()
    assert info["loss"][-1].mean() < 0.2 * info["loss"][0].mean()
    # the two strongest sliders are found with the right sign and rough size
    assert (theta[:, S.INDEX["exposure"]] - 0.6).abs().mean() < 0.3
    warm = theta[:, S.INDEX["temperature"]]
    assert (warm > 0).all() and warm.mean() > 0.2


def test_m1_sparsity_prior_gives_fewer_active_sliders(photos):
    target = render(photos, EDIT)
    dense, _ = estimate_theta(photos, target, M1Config(steps=120, size=64, l1=0.0))
    sparse, _ = estimate_theta(photos, target, M1Config(steps=120, size=64, l1=2e-2))
    assert (sparse != 0).sum() < (dense != 0).sum()


def test_m2_shapes_ranges_and_checkpoint_roundtrip(photos, tmp_path):
    torch.manual_seed(0)
    model = RefGradeNet(pretrained=False).eval()
    source, reference = neutral_render(photos), render(photos.roll(1, 0), EDIT)
    with torch.no_grad():
        theta = model(source, reference)
    assert theta.shape == (4, 26) and (theta.abs() <= S.limits()).all()
    save_checkpoint(tmp_path / "m2.pt", model, epoch=1)
    with torch.no_grad():
        again = load_model(tmp_path / "m2.pt")(source, reference)
    assert torch.allclose(theta, again, atol=1e-5)
    assert len(model.param_groups(1e-4, 1e-5)) == 2


def test_m2_trains_end_to_end_through_the_renderer(photos):
    torch.manual_seed(0)
    model = RefGradeNet(pretrained=False).train()
    pred = model(neutral_render(photos), render(photos.roll(1, 0), EDIT))
    loss = (render(photos, pred) - render(photos, EDIT)).abs().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_api_runs_every_method(photos):
    torch.manual_seed(0)
    model = RefGradeNet(pretrained=False).eval()
    reference = render(photos.roll(1, 0), EDIT)
    cfg = M1Config(steps=20, size=48)
    for method in ("b0", "m1", "m2", "a2"):
        image, theta = apply(method, photos, reference, model, cfg)
        assert image.shape == photos.shape and image.min() >= 0 and image.max() <= 1
        assert (theta is None) == (method == "b0")
    result = grade(photos[0], reference[0], "m1", m1=cfg)
    assert result.image.shape == photos[0].shape and result.theta.shape == (26,) and result.seconds > 0
