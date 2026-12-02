import csv
import argparse
import importlib.util
import io
import json
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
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


def _prepare_module():
    spec = importlib.util.spec_from_file_location("prepare_fivek", Path(__file__).parents[1] / "scripts" / "prepare_fivek.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fivek_index_and_split_ship_with_the_project(tmp_path):
    prepare = _prepare_module()
    prepare.seed(tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    splits = json.loads((tmp_path / "raw_512" / "splits.json").read_text())
    assert len(index) == 5000
    assert [len(splits[k]) for k in ("train", "val", "test")] == [4000, 500, 500]
    assert splits == make_splits(sorted(index))  # the shipped split is the reproducible one
    (tmp_path / "index.json").write_text("{}")
    prepare.seed(tmp_path)
    assert (tmp_path / "index.json").read_text() == "{}"  # a folder's own files are never overwritten


def test_fivek_raw_fetches_test_photos_first_and_rejects_a_stale_index(tmp_path, monkeypatch, capsys):
    prepare = _prepare_module()
    payload = {"data": b"II*\x00" + bytes(64)}

    class FakeFetcher:
        def __init__(self, url):
            pass

        def get_resumable(self, start, end):
            return payload["data"]

    monkeypatch.setattr(prepare, "RangeFetcher", FakeFetcher)
    monkeypatch.setattr(prepare, "raw_to_cache", lambda dng, out_path, size: np.save(out_path, np.zeros((2, 2, 3), np.float16)))
    args = argparse.Namespace(out=str(tmp_path), source=prepare.TAR_URL, names=None, limit=5, workers=2, size=512, dry_run=False)
    cached = lambda: sorted(p.stem for p in (tmp_path / "raw_512").glob("*.npy"))  # noqa: E731

    prepare.cmd_raw(argparse.Namespace(**{**vars(args), "dry_run": True}))
    assert cached() == [] and "nothing fetched" in capsys.readouterr().out

    prepare.cmd_raw(args)
    splits = json.loads((tmp_path / "raw_512" / "splits.json").read_text())
    assert cached() == splits["test"][:5]
    out = capsys.readouterr().out
    assert "test 5/500, val 0/500, train 0/4000" in out and "MB/s with 2 connections" in out

    names = splits["train"][:3] + splits["val"][:2] + splits["test"][:2]
    assert prepare.by_split(tmp_path, sorted(names)) == splits["test"][:2] + splits["val"][:2] + splits["train"][:3]

    payload["data"] = b"<html>not a photo</html>"  # what a changed archive would return
    prepare.cmd_raw(args)
    out = capsys.readouterr().out
    assert "5 failed" in out and "rebuild" in out and len(cached()) == 5


def test_fivek_expert_address_encodes_names_with_spaces():
    prepare = _prepare_module()
    url = prepare.expert_url("c", "a2890-2004-03-29 08-35-06 CRW_5767")
    assert url.endswith("/tiff16_c/a2890-2004-03-29%2008-35-06%20CRW_5767.tif")
    assert prepare.expert_url("c", "a0001-jmac_DSC1459").endswith("/tiff16_c/a0001-jmac_DSC1459.tif")
    names = [n for split in json.loads(prepare.BUNDLED["raw_512/splits.json"].read_text()).values() for n in split]
    assert all(" " not in prepare.expert_url("c", n) for n in names)  # http.client refuses a raw space


def _write_scores(folder, methods):
    """methods: name -> dE00 per case. The other columns get fixed values."""
    folder.mkdir(parents=True)
    lines = ["image,method,dE00,PSNR,SSIM,LPIPS,theta_MAE,seconds"]
    for name, values in methods.items():
        lines += [f"{i},{name},{v},20.0,0.8,0.1,{'' if name == 'none' else 0.25},0.001" for i, v in enumerate(values)]
    (folder / "per_image.csv").write_text("\n".join(lines) + "\n")


def test_combined_table_adds_the_l2_models_as_a3_and_checks_the_cases_match(tmp_path):
    spec = importlib.util.spec_from_file_location("combine_results", Path(__file__).parents[1] / "scripts" / "combine_results.py")
    combine_results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combine_results)

    floor = [8.0 + 0.1 * i for i in range(30)]
    _write_scores(tmp_path / "base", {"none": floor, "m2": [v - 2 for v in floor], "a1": floor})
    _write_scores(tmp_path / "l2", {"none": floor, "m2": [v - 2.5 for v in floor], "a1": [v - 3 for v in floor]})
    table = "\n".join(combine_results.combine(tmp_path / "base", tmp_path / "l2", tmp_path / "out", "t1"))

    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")] for line in table.splitlines() if line.count("|") == 11}
    assert list(rows)[2:] == ["-", "M2", "A1", "A3", "A1+A3"]  # after the header: the brief's rows, then L2
    assert rows["M2"][3] == "7.450" and rows["M2"][8].startswith("-2.00") and rows["M2"][9] == "100%"
    assert rows["A1"][8] == "0.00" and rows["A1"][9] == ""  # a model that never edits is not "better half the time"
    assert rows["A1+A3"][8].startswith("-3.00")
    assert "| A3 | -0.50 [-0.50, -0.50] | 100% |" in table  # adjustments are also set against M2
    methods = {line.split(",")[1] for line in (tmp_path / "out" / "per_image.csv").read_text().splitlines()[1:]}
    assert methods == {"none", "m2", "a1", "a3", "a1+a3"}

    # Scores from a different set of cases must not be joined.
    _write_scores(tmp_path / "other", {"none": [v + 1 for v in floor], "m2": floor, "a1": floor})
    with pytest.raises(SystemExit):
        combine_results.combine(tmp_path / "base", tmp_path / "other", tmp_path / "out2", "t1")


def _load_script(name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_result_charts_draw_from_a_results_folder_and_keep_other_captions(tmp_path):
    figures = _load_script("make_figures")
    floor = [4.0 + 0.4 * i for i in range(40)]  # the weakest quarter is the first ten cases: mean 5.8
    methods = {"none": floor, "b0": [v + 6 for v in floor], "m1": [v + 5 for v in floor], "m2": [0.5 * v + 2 for v in floor],
               "a1": floor, "a2": [v + 5 for v in floor], "a3": [0.5 * v + 1.9 for v in floor], "a1+a3": [0.5 * v + 1.8 for v in floor]}
    for test in ("t1", "t2"):
        _write_scores(tmp_path / "main" / test, methods)
    for name, value in (("per_slider_mae.csv", "0.3"), ("per_slider_corr.csv", "0.5")):
        rows = [",".join(["method", *S.NAMES])] + [",".join([m, *[value] * len(S.NAMES)]) for m in ("m1", "m2", "a2", "a3", "a1+a3")]
        rows.append(",".join(["a1", *[""] * len(S.NAMES)]))  # a model that never moves has no correlation
        (tmp_path / "main" / "t1" / name).write_text("\n".join(rows) + "\n")

    out = tmp_path / "figures"
    out.mkdir()
    (out / "captions.md").write_text("# Figures\n\n## error_maps.png\n\nKept from an earlier run.\n")
    figures.style()
    book = figures.Book(out)
    figures.figure_bars(tmp_path / "main", book)
    figures.figure_per_case(tmp_path / "main", book)
    figures.figure_heatmaps(tmp_path / "main", book)
    book.write_captions()

    for name in ("results_against_no_edit.png", "results_m2_per_case.png", "per_slider_mae.png", "per_slider_corr.png"):
        assert (out / name).stat().st_size > 5000, name
    captions = (out / "captions.md").read_text()
    assert "## results_m2_per_case.png" in captions
    assert "weakest look M2 moves ΔE00 from 5.8 to 4.9" in captions  # the caption's numbers come from the scores
    assert "## error_maps.png\n\nKept from an earlier run." in captions  # a group not drawn this time keeps its caption


def test_demo_pair_slider_text_is_in_lightroom_units():
    pairs = _load_script("make_demo_pairs")
    theta = S.from_dict({"exposure": -0.7, "temperature": -0.5, "hue_blue": -0.4})
    assert pairs.describe(theta) == "Exposure -0.70 EV, Temperature -50, Blue hue -80"
    assert pairs.describe(torch.zeros(len(S.NAMES))) == "no change"
    nearly_zero = S.from_dict({"exposure": -0.001})
    assert pairs.describe(nearly_zero, ["exposure", "contrast"]) == "Exposure +0.00 EV, Contrast +0"


def test_demo_pairs_from_own_photos_skip_named_files_and_leave_the_folder_alone(tmp_path, monkeypatch):
    from refgrade.model import RefGradeNet, save_checkpoint

    pairs = _load_script("make_demo_pairs")
    photos = tmp_path / "trip"
    photos.mkdir()
    rng = np.random.default_rng(0)
    for i in range(5):
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(photos / f"photo-{i}.jpg")
    save_checkpoint(tmp_path / "m2.pt", RefGradeNet(pretrained=False), epoch=1)
    base = ["make_demo_pairs.py", "--photos", str(photos), "--m2", str(tmp_path / "m2.pt"), "--out", str(tmp_path / "pairs"), "--tries", "3"]

    monkeypatch.setattr(sys, "argv", base + ["--skip", "photo-4"])
    pairs.main()
    written = json.loads((tmp_path / "pairs" / "pairs.json").read_text())
    assert [p["photos"] for p in written] == ["own photos"] * len(pairs.LOOKS)  # the named looks only, no Expert C pairs
    assert all("4 to draw from" in p["about"] for p in written)  # five photos, one skipped
    assert all((tmp_path / "pairs" / p[kind]).exists() for p in written for kind in ("source", "reference", "target"))
    assert sorted(f.name for f in photos.iterdir()) == [f"photo-{i}.jpg" for i in range(5)]  # nothing is written beside the photos

    # A skip that matches no file would let that photo through unnoticed, so it stops.
    monkeypatch.setattr(sys, "argv", base + ["--skip", "photo-3 photo-4"])
    with pytest.raises(SystemExit, match="photo-3 photo-4"):
        pairs.main()


def test_demo_lists_each_folder_of_prepared_pairs_as_its_own_group(tmp_path):
    gr = pytest.importorskip("gradio")
    demo = _load_script("demo", folder="app")
    for name, photos in (("own", "own photos"), ("fivek", "FiveK test photos")):
        (tmp_path / name).mkdir()
        Image.new("RGB", (32, 24), "gray").save(tmp_path / name / "a.png")
        pair = {"title": "A look", "about": "note", "photos": photos, "source": "a.png", "reference": "a.png", "target": "a.png"}
        (tmp_path / name / "pairs.json").write_text(json.dumps([pair]))
    blocks = demo.build(tmp_path / "no_weights.pt", torch.device("cpu"), [tmp_path / "own", tmp_path / "fivek", tmp_path / "absent"])
    labels = [block.label for block in blocks.blocks.values() if isinstance(block, gr.Dataset)]
    assert labels == [demo.GROUP_LABELS["own photos"], demo.GROUP_LABELS["FiveK test photos"]]  # a missing folder is simply not listed


def test_shipped_demo_examples_are_complete_and_only_our_own_photos():
    """app/examples is tracked by git in a public repository: FiveK pairs, files
    with camera data, or a pairs.json naming the original files must not land there."""
    folder = Path(__file__).parents[1] / "app" / "examples"
    text = (folder / "pairs.json").read_text()
    pairs = json.loads(text)
    assert len(pairs) == 4 and {p["photos"] for p in pairs} == {"own photos"}
    listed = {p[kind] for p in pairs for kind in ("source", "reference", "target")}
    assert listed == {f.name for f in folder.iterdir()} - {"pairs.json"}  # every file is listed, every listed file exists
    for name in listed:
        with Image.open(folder / name) as image:
            assert max(image.size) <= 512 and not image.getexif() and not image.info, name
    assert "/" not in "".join(listed) and "Users" not in text

