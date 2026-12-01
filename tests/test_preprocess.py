import torch

from refgrade.preprocess import add_sensor_noise, bilateral_filter, naive_subsample, pyramid_downsample, random_noise_levels, resize_square


def test_pyramid_hits_target_size_and_keeps_mean():
    x = torch.rand(3, 1700, 2560, generator=torch.Generator().manual_seed(0))
    small = pyramid_downsample(x, 512)
    assert small.shape == (3, 340, 512)
    assert abs(small.mean() - x.mean()) < 2e-3
    assert pyramid_downsample(small, 512).shape == small.shape  # already small: unchanged
    assert resize_square(x, 256).shape == (3, 256, 256)


def test_pyramid_removes_aliasing_that_naive_subsampling_keeps():
    # one-pixel stripes: the true local average is mid-grey
    x = torch.zeros(3, 1024, 1024)
    x[..., ::2] = 1.0
    assert naive_subsample(x, 512).std() == 0 and naive_subsample(x, 512).mean() in (0.0, 1.0)  # all black or all white
    assert (pyramid_downsample(x, 512) - 0.5).abs().max() < 0.05


def test_noise_follows_the_poisson_gaussian_variance():
    g = torch.Generator().manual_seed(0)
    x = torch.full((1, 3, 256, 256), 0.25)
    noisy = add_sensor_noise(x, shot=4e-3, read=1e-2, generator=g)
    expected = (4e-3 * 0.25 + 1e-2**2) ** 0.5
    assert abs(noisy.std().item() - expected) / expected < 0.03
    assert abs(noisy.mean().item() - 0.25) < 1e-3
    shot, read = random_noise_levels(100, generator=g)
    assert shot.min() >= 1e-4 and shot.max() <= 1e-2 and read.min() >= 5e-4 and read.max() <= 1e-2


def test_bilateral_denoises_flat_areas_but_keeps_edges():
    g = torch.Generator().manual_seed(0)
    clean = torch.zeros(1, 3, 64, 64)
    clean[..., 32:] = 0.8
    clean = clean + 0.1
    noisy = clean + 0.03 * torch.randn(clean.shape, generator=g)
    out = bilateral_filter(noisy, sigma_space=2.0, sigma_range=0.1)
    assert (out - clean).std() < 0.4 * (noisy - clean).std()  # noise removed
    assert (out[..., 31] - 0.1).abs().mean() < 0.02 and (out[..., 32] - 0.9).abs().mean() < 0.02  # step still sharp
