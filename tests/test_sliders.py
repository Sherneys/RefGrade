import torch

from refgrade import sliders as S


def test_layout():
    assert S.NUM_SLIDERS == 26
    assert S.NAMES[0] == "exposure" and S.NAMES[10] == "hue_red" and S.NAMES[25] == "sat_magenta"
    assert S.limits().tolist()[:3] == [1.5, 1.0, 1.0]
    assert set(S.limits()[S.HUE].tolist()) == {0.5}


def test_sampling_is_sparse_and_in_range():
    theta = S.sample_theta(4000, generator=torch.Generator().manual_seed(0))
    assert theta.shape == (4000, 26)
    assert (theta.abs() <= S.limits()).all()
    active = (theta != 0).float().mean()
    assert 0.47 < active < 0.53


def test_dict_roundtrip_and_lightroom_units():
    theta = S.from_dict({"exposure": 0.35, "temperature": 0.18, "shadows": 0.25, "sat_orange": -0.15, "hue_blue": 0.25})
    assert S.from_dict(S.to_dict(theta)).equal(theta)
    lr = S.to_lightroom(theta)
    assert lr["exposure"] == 0.35 and lr["temperature"] == 18 and lr["shadows"] == 25
    assert lr["sat_orange"] == -15 and lr["hue_blue"] == 50  # hue +-0.5 spans +-100
    text = S.format_table(theta)
    assert "Exposure" in text and "+0.35 EV" in text and "Contrast" not in text
