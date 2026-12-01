import csv
import importlib.util
import io
import json
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from refgrade import sliders as S
from refgrade.cli import main as cli_main
from refgrade.data import PhotoStore, SyntheticTriplets, load_or_make_splits, make_splits, render_triplets
from refgrade.metrics import image_metrics, theta_abs_error
from refgrade.pipeline import neutral_render, render
from refgrade.xmp import crs_settings, save_xmp, theta_to_xmp

CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"


def test_xmp_is_wellformed_and_carries_all_26_settings():
    theta = S.from_dict({"exposure": 0.35, "temperature": 0.18, "shadows": 0.25, "sat_orange": -0.15, "hue_aqua": -0.5})
    root = ET.fromstring(theta_to_xmp(theta, name='Warm & "soft"'))
    desc = root.find(f"{RDF}RDF/{RDF}Description")
    assert desc.get(f"{CRS}Exposure2012") == "+0.35"
    assert desc.get(f"{CRS}IncrementalTemperature") == "+18"
    assert desc.get(f"{CRS}Shadows2012") == "+25"
    assert desc.get(f"{CRS}SaturationAdjustmentOrange") == "-15"
    assert desc.get(f"{CRS}HueAdjustmentAqua") == "-100"
    assert desc.get(f"{CRS}Contrast2012") == "+0"
    assert desc.get(f"{CRS}PresetType") == "Normal" and len(desc.get(f"{CRS}UUID")) == 32
    assert desc.find(f"{CRS}Name/{RDF}Alt/{RDF}li").text == 'Warm & "soft"'
    assert len(crs_settings(theta)) == 26


def _photo_folder(tmp_path: Path, n: int = 12) -> Path:
    g = np.random.default_rng(0)
    folder = tmp_path / "photos"
    folder.mkdir()
    for i in range(n):
        base = g.random((6, 8, 3))
        Image.fromarray((np.kron(base, np.ones((16, 16, 1))) * 255).astype(np.uint8)).save(folder / f"p{i:03d}.png")
    return folder


def test_splits_are_disjoint_and_stable(tmp_path):
    names = [f"a{i:04d}" for i in range(5000)]
    splits = make_splits(names)
    assert [len(splits[k]) for k in ("train", "val", "test")] == [4000, 500, 500]
    assert not set(splits["train"]) & set(splits["val"]) and not set(splits["val"]) & set(splits["test"])
    assert make_splits(list(reversed(names))) == splits
    store = PhotoStore(_photo_folder(tmp_path))
    first = load_or_make_splits(store.root, store.names)
    assert load_or_make_splits(store.root, ["something", "else"]) == first  # the saved file wins


def test_triplets_are_reproducible_and_render_consistently(tmp_path):
    store = PhotoStore(_photo_folder(tmp_path))
    data = SyntheticTriplets(store, store.names, per_photo=3, size=32)
    assert len(data) == 36
    a, b = data[7], data[7]
    assert a["theta"].equal(b["theta"]) and a["source"].equal(b["source"]) and a["other"].equal(b["other"])
    assert not a["source"].equal(a["other"])  # the reference comes from another photo
    raw = torch.utils.data.default_collate([data[i] for i in range(4)])
    batch = render_triplets(raw, "cpu", noise=True)
    assert batch["source"].shape == batch["reference"].shape == batch["target"].shape == (4, 3, 32, 32)
    assert torch.allclose(batch["target"], render(batch["linear"], batch["theta"]))
    assert torch.allclose(batch["source"], neutral_render(batch["linear"]))


def test_metrics_on_identical_and_different_images(photos):
    a = neutral_render(photos)
    b = render(photos, S.from_dict({"exposure": 0.5}))
    same = image_metrics(a, a, with_lpips=False)
    diff = image_metrics(a, b, with_lpips=False)
    assert same["dE00"].max() < 1e-2 and same["SSIM"].min() > 0.999 and same["PSNR"].min() > 60
    assert (diff["dE00"] > 1).all() and (diff["SSIM"] < 0.999).all() and (diff["PSNR"] < 40).all()
    err = theta_abs_error(S.from_dict({"exposure": 1.5}), torch.zeros(26))
    assert err[0] == 1.0 and err[1:].sum() == 0  # normalised by the slider range


def test_cli_writes_photo_sliders_and_preset(tmp_path, photos):
    folder = _photo_folder(tmp_path, 2)
    out = tmp_path / "out"
    cli_main([str(folder / "p000.png"), str(folder / "p001.png"), "--method", "m1", "--out", str(out)])
    assert (out / "edited.jpg").exists() and (out / "preset.xmp").exists()
    saved = json.loads((out / "sliders.json").read_text())
    assert len(saved["theta"]) == 26 and set(saved["lightroom"]) == set(S.NAMES)
    ET.parse(out / "preset.xmp")


def test_training_resumes_from_its_last_checkpoint(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("train_m2", Path(__file__).parents[1] / "scripts" / "train_m2.py")
    train = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "train_m2", train)  # its dataclass looks the module up by name
    spec.loader.exec_module(train)
    run = tmp_path / "run"
    args = ["train_m2.py", "--data", str(_photo_folder(tmp_path)), "--out", str(run), "--per-photo", "1", "--val-per-photo", "1"]
    args += ["--batch-size", "4", "--workers", "0", "--pretrained", "false", "--device", "cpu", "--resume", "true"]

    def epochs_logged(total: int) -> list[str]:
        monkeypatch.setattr(sys, "argv", [*args, "--epochs", str(total)])
        train.main()
        with (run / "log.csv").open() as f:
            return [row["epoch"] for row in csv.DictReader(f)]

    assert epochs_logged(1) == ["1"]
    after_one = torch.load(run / "last.pt", weights_only=True)
    assert epochs_logged(2) == ["1", "2"]  # epoch 1 is not repeated
    after_two = torch.load(run / "last.pt", weights_only=True)
    assert after_two["epoch"] == 2 and after_two["scheduler"]["last_epoch"] == 2 * after_one["scheduler"]["last_epoch"]
    assert epochs_logged(2) == ["1", "2"]  # a finished run is left alone


def test_remote_tar_index_reads_only_headers(tmp_path):
    spec = importlib.util.spec_from_file_location("prepare_fivek", Path(__file__).parents[1] / "scripts" / "prepare_fivek.py")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)

    payloads = {f"fivek_dataset/raw_photos/HQa1to700/photos/a{i:04d}-x.dng": bytes([i]) * (50_000 + i) for i in range(1, 6)}
    tar_path = tmp_path / "fake.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name, data in payloads.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        note = tarfile.TarInfo("fivek_dataset/readme.txt")
        note.size = 3
        tar.addfile(note, io.BytesIO(b"abc"))
    blob = tar_path.read_bytes()
    fetched = []

    def fetch(start: int, end: int) -> bytes:
        fetched.append(end - start)
        return blob[start:end]

    index = prepare.build_index(fetch, len(blob), progress=False)
    assert sorted(index) == [f"a{i:04d}-x" for i in range(1, 6)]
    assert sum(fetched) < 0.2 * len(blob)  # headers only, not the photos
    for name, data in payloads.items():
        entry = index[Path(name).stem]
        assert blob[entry["offset"] : entry["offset"] + entry["size"]] == data
