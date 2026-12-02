"""Evaluate the estimators and write the results table.

T1 (synthetic, true theta known):
    uv run python scripts/evaluate.py t1 --data data/fivek/raw_512 --m2 runs/m2_full/best.pt --a1 runs/a1_theta_only/best.pt

T2 (FiveK expert edits: reference = expert's edit of another photo):
    uv run python scripts/evaluate.py t2 --data data/fivek/raw_512 --expert data/fivek/expert_c_512 --m2 runs/m2_full/best.pt

Outputs in ``--out``: ``summary.md`` (the table for the slides), ``per_image.csv``,
and for T1 ``per_slider_mae.csv`` plus ``per_slider_mae.png`` (the heatmap) and
``per_slider_corr.csv`` (correlation of each predicted slider with its true value).
Methods whose checkpoint is missing are skipped.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from refgrade import sliders as S
from refgrade.api import apply, pick_device
from refgrade.data import ExpertPairs, PhotoStore, SyntheticTriplets, load_or_make_splits, render_triplets
from refgrade.metrics import image_metrics, theta_abs_error
from refgrade.model import load_model
from refgrade.optimize import M1Config
from refgrade.pipeline import neutral_render

ROWS = {  # id -> (method passed to refgrade.api, which checkpoint, label)
    "none": (None, None, "No edit (source as is)"),
    "b0": ("b0", None, "Reinhard colour transfer (classical baseline)"),
    "m1": ("m1", None, "Classical optimisation of theta"),
    "m2": ("m2", "m2", "Deep-learning regressor, full loss"),
    "a1": ("m2", "a1", "Adjustment 1 - M2 trained with theta-loss only"),
    "a2": ("a2", "m2", "Adjustment 2 - M2 prediction refined by M1 (hybrid)"),
}


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def batches(args, store, names, device):
    """Yield dicts with linear, reference, target (and theta for T1)."""
    if args.test == "t1":
        data = SyntheticTriplets(store, names, per_photo=args.per_photo, size=args.size, augment=False, seed=1234)
        for raw in DataLoader(data, batch_size=args.batch_size, num_workers=args.workers):
            yield render_triplets(raw, device, noise=False)
    else:
        data = ExpertPairs(store, args.expert, names)
        for item in DataLoader(data, batch_size=None, num_workers=args.workers):
            linear = item["linear"].to(device)[None]
            target = item["target"].to(device)[None]
            if target.shape[-2:] != linear.shape[-2:]:  # RAW and expert renders can differ by a few pixels
                target = F.interpolate(target, size=linear.shape[-2:], mode="bilinear", antialias=True, align_corners=False)
            yield {"linear": linear, "reference": item["reference"].to(device)[None], "target": target}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=["t1", "t2"])
    parser.add_argument("--data", default="data/fivek/raw_512")
    parser.add_argument("--expert", default="data/fivek/expert_c_512", help="expert edits (T2 only)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", nargs="+", default=list(ROWS), choices=list(ROWS))
    parser.add_argument("--m2", default="runs/m2_full/best.pt")
    parser.add_argument("--a1", default="runs/a1_theta_only/best.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--per-photo", type=int, default=4, help="T1: random theta per test photo")
    parser.add_argument("--size", type=int, default=256, help="T1: evaluation resolution")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N photos of the split")
    parser.add_argument("--m1-l1", type=float, default=M1Config.l1, help="M1 sparsity weight")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = pick_device(args.device)
    out = Path(args.out or f"results/{args.test}")
    out.mkdir(parents=True, exist_ok=True)

    store = PhotoStore(args.data)
    names = [n for n in load_or_make_splits(store.root, store.names)[args.split] if n in store.paths]
    names = names[: args.limit] if args.limit else names

    checkpoints = {"m2": Path(args.m2), "a1": Path(args.a1)}
    models, methods = {}, []
    for row in args.methods:
        ckpt = ROWS[row][1]
        if ckpt and not checkpoints[ckpt].exists():
            print(f"skipping {row}: no checkpoint at {checkpoints[ckpt]}")
            continue
        if ckpt and ckpt not in models:
            models[ckpt] = load_model(checkpoints[ckpt], device)
        methods.append(row)

    records: list[dict] = []
    slider_error = {m: [] for m in methods}
    slider_values = {m: [] for m in methods}  # (predicted, true), normalised
    index = 0
    for batch in tqdm(batches(args, store, names, device), desc=f"{args.test} on {len(names)} photos"):
        n = batch["linear"].shape[0]
        for row in methods:
            method, ckpt, _ = ROWS[row]
            sync(device)
            start = time.perf_counter()
            if method is None:
                image, theta = neutral_render(batch["linear"]), None
            else:
                image, theta = apply(method, batch["linear"], batch["reference"], models.get(ckpt), M1Config(l1=args.m1_l1))
            sync(device)
            seconds = (time.perf_counter() - start) / n
            scores = image_metrics(image, batch["target"], with_lpips=not args.no_lpips)
            if theta is not None and "theta" in batch:
                err = theta_abs_error(theta, batch["theta"]).cpu()
                slider_error[row].append(err)
                slider_values[row].append((S.normalise(theta).cpu(), S.normalise(batch["theta"]).cpu()))
                scores["theta_MAE"] = err.mean(-1)
            for i in range(n):
                records.append({"image": index + i, "method": row, "seconds": seconds, **{k: float(v[i]) for k, v in scores.items()}})
        index += n

    # ---- per-image CSV -------------------------------------------------------
    columns = ["image", "method", "dE00", "PSNR", "SSIM", "LPIPS", "theta_MAE", "seconds"]
    with (out / "per_image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(records)

    # ---- summary table -------------------------------------------------------
    def mean(row: str, key: str) -> str:
        values = torch.tensor([r[key] for r in records if r["method"] == row and key in r])
        values = values[~values.isnan()]
        if not len(values):
            return "n/a"
        return f"{values.mean():.4f}" if key == "seconds" else f"{values.mean():.3f}"

    title = "T1 synthetic" if args.test == "t1" else "T2 FiveK expert"
    lines = [
        f"### {title} - {index} test cases from {len(names)} photos",
        "",
        "| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) | Time / img (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in methods:
        cells = [mean(row, k) for k in ("dE00", "PSNR", "SSIM", "LPIPS", "theta_MAE", "seconds")]
        lines.append(f"| {row.upper() if row != 'none' else '-'} | {ROWS[row][2]} | " + " | ".join(cells) + " |")
    lines += ["", f"Device: {device}. Time is wall-clock per image inside a batch of {args.batch_size if args.test == 't1' else 1}."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- per-slider error heatmap (T1) --------------------------------------
    rows = [m for m in methods if slider_error[m]]
    if rows:
        table = torch.stack([torch.cat(slider_error[m]).mean(0) for m in rows])
        with (out / "per_slider_mae.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", *S.NAMES])
            for m, values in zip(rows, table.tolist()):
                writer.writerow([m, *(f"{v:.4f}" for v in values)])
        # theta-MAE rewards answering zero, because half of the true values are
        # zero. Correlation asks the other question: does the prediction move
        # with the truth at all? Blank where a method's output never changes.
        with (out / "per_slider_corr.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", *S.NAMES])
            for m in rows:
                pred, true = (torch.cat(part) for part in zip(*slider_values[m]))
                pred, true = pred - pred.mean(0), true - true.mean(0)
                corr = (pred * true).sum(0) / (pred.norm(dim=0) * true.norm(dim=0))
                writer.writerow([m, *("" if pred[:, i].abs().max() < 1e-3 else f"{corr[i]:.3f}" for i in range(S.NUM_SLIDERS))])
        fig, ax = plt.subplots(figsize=(13, 0.6 * len(rows) + 2.2))
        im = ax.imshow(table.numpy(), cmap="magma", aspect="auto", vmin=0)
        ax.set_xticks(range(S.NUM_SLIDERS), S.NAMES, rotation=60, ha="right")
        ax.set_yticks(range(len(rows)), [r.upper() for r in rows])
        for y in range(len(rows)):
            for x in range(S.NUM_SLIDERS):
                ax.text(x, y, f"{table[y, x]:.2f}", ha="center", va="center", fontsize=7, color="white" if table[y, x] < 0.6 * table.max() else "black")
        fig.colorbar(im, ax=ax, label="theta-MAE (normalised slider units)")
        ax.set_title("Per-slider error on T1: which sliders are hard to recover")
        fig.tight_layout()
        fig.savefig(out / "per_slider_mae.png", dpi=160)
    print(f"\nresults written to {out}/")


if __name__ == "__main__":
    main()
