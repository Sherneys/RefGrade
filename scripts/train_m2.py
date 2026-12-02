"""Train the deep-learning estimator M2 on synthetic slider-edit triplets.

    uv run python scripts/train_m2.py --data data/fivek/raw_512 --out runs/m2_full
    uv run python scripts/train_m2.py --data data/fivek/raw_512 --out runs/a1_theta_only --loss theta_only

Loss (``--loss full``):

    L = L_theta(theta', theta) + lambda_image * L1_Lab(E(I; theta'), E(I; theta)) + lambda_hist * L_hist

Several different theta give the same look, so the theta term alone punishes
valid answers; the two image terms judge the *rendered result* instead, which
is possible only because the edit pipeline is differentiable.
``--loss theta_only`` drops them (ablation A1).

L_theta is L1, as in the brief. ``--theta-loss l2`` (or ``huber``) swaps it: L1
settles on the median slider value, which is zero for a slider that is left
alone half of the time, and that is how the first A1 run collapsed to "no edit".
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from refgrade.api import pick_device
from refgrade.data import PhotoStore, SyntheticTriplets, load_or_make_splits, render_triplets
from refgrade.losses import downsample_for_stats, lab_l1, style_loss, style_stats, theta_l1, theta_loss
from refgrade.metrics import mean_delta_e
from refgrade.model import RefGradeNet, save_checkpoint
from refgrade.pipeline import render


@dataclass
class TrainConfig:
    data: str = "data/fivek/raw_512"  # folder of photos (FiveK cache or any images)
    out: str = "runs/m2_full"
    loss: str = "full"  # full | theta_only
    theta_loss: str = "l1"  # l1 | l2 | huber: how the slider error is penalised
    epochs: int = 30
    batch_size: int = 32
    lr_head: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 1e-2
    lambda_image: float = 1.0
    lambda_hist: float = 0.5
    per_photo: int = 20  # random theta per training photo -> 4,000 x 20 = 80,000 triplets
    val_per_photo: int = 4
    patience: int = 5  # early stopping: epochs without a better validation dE00
    noise: bool = True  # P2: Poisson-Gaussian noise on the reference
    pretrained: bool = True  # ImageNet weights for the encoder
    workers: int = 4
    seed: int = 0
    device: str = "auto"
    limit: int = 0  # use only the first N train photos (0 = all); for quick trials
    resume: bool = False  # carry on from <out>/last.pt if it is there (jobs with a time limit)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        kind = (lambda s: s.lower() in ("1", "true", "yes")) if f.type == "bool" else {"int": int, "float": float, "str": str}[f.type]
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=f.default)
    return TrainConfig(**vars(parser.parse_args()))


def compute_loss(cfg: TrainConfig, pred: torch.Tensor, batch: dict) -> tuple[torch.Tensor, dict]:
    parts = {"theta": theta_loss(pred, batch["theta"], cfg.theta_loss).mean()}
    loss = parts["theta"]
    if cfg.loss == "full":
        rendered = render(batch["linear"], pred)
        parts["image"] = lab_l1(rendered, batch["target"]).mean()
        parts["hist"] = style_loss(
            style_stats(downsample_for_stats(rendered)),
            style_stats(downsample_for_stats(batch["target"])),
        ).mean()
        loss = loss + cfg.lambda_image * parts["image"] + cfg.lambda_hist * parts["hist"]
    elif cfg.loss != "theta_only":
        raise ValueError(f"unknown loss '{cfg.loss}'")
    return loss, {k: float(v.detach()) for k, v in parts.items()}


@torch.no_grad()
def validate(model: RefGradeNet, loader: DataLoader, device) -> dict:
    model.eval()
    delta_e, theta_err, n = 0.0, 0.0, 0
    for raw in loader:
        batch = render_triplets(raw, device, noise=False)
        pred = model(batch["source"], batch["reference"])
        delta_e += float(mean_delta_e(render(batch["linear"], pred), batch["target"]).sum())
        theta_err += float(theta_l1(pred, batch["theta"]).sum())
        n += pred.shape[0]
    return {"val_dE00": delta_e / n, "val_theta_mae": theta_err / n}


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    store = PhotoStore(cfg.data)
    splits = load_or_make_splits(store.root, store.names)
    train_names = [n for n in splits["train"] if n in store.paths]
    val_names = [n for n in splits["val"] if n in store.paths]
    if cfg.limit:
        train_names, val_names = train_names[: cfg.limit], val_names[: max(2, cfg.limit // 8)]

    train_set = SyntheticTriplets(store, train_names, cfg.per_photo, augment=True, seed=cfg.seed)
    val_set = SyntheticTriplets(store, val_names, cfg.val_per_photo, augment=False, seed=cfg.seed + 1)
    loader_args = dict(batch_size=cfg.batch_size, num_workers=cfg.workers, persistent_workers=cfg.workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=len(train_set) >= cfg.batch_size, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    print(f"device {device} | {len(train_names)} train photos -> {len(train_set)} triplets | {len(val_names)} val photos -> {len(val_set)} triplets")

    model = RefGradeNet(pretrained=cfg.pretrained).to(device)
    optimiser = torch.optim.AdamW(model.param_groups(cfg.lr_head, cfg.lr_encoder), weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))

    best, stale, first_epoch = float("inf"), 0, 1
    if cfg.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        best, stale = state["best"], state["stale"]
        first_epoch = cfg.epochs + 1 if stale >= cfg.patience else state["epoch"] + 1
        torch.manual_seed(cfg.seed + state["epoch"])  # do not replay the first epochs' shuffles
        print(f"resuming after epoch {state['epoch']} (best validation dE00 {best:.3f})")

    log_path = out / "log.csv"
    for epoch in range(first_epoch, cfg.epochs + 1):
        model.train()
        start, sums, seen = time.time(), {}, 0
        for raw in tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False):
            batch = render_triplets(raw, device, noise=cfg.noise)
            pred = model(batch["source"], batch["reference"])
            loss, parts = compute_loss(cfg, pred, batch)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
            seen += 1

        row = {"epoch": epoch, **{f"train_{k}": v / seen for k, v in sums.items()}, **validate(model, val_loader, device)}
        row["lr_head"] = optimiser.param_groups[1]["lr"]
        row["seconds"] = round(time.time() - start, 1)
        new_file = not log_path.exists() or epoch == 1
        with log_path.open("w" if new_file else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

        if row["val_dE00"] < best:
            best, stale = row["val_dE00"], 0
            save_checkpoint(out / "best.pt", model, epoch=epoch, val_dE00=best)
        else:
            stale += 1
        # last.pt holds everything --resume needs to carry on from this epoch
        save_checkpoint(
            out / "last.pt", model, epoch=epoch, val_dE00=row["val_dE00"], best=best, stale=stale,
            optimiser=optimiser.state_dict(), scheduler=scheduler.state_dict(),
        )
        if stale >= cfg.patience:
            print(f"early stop: validation dE00 has not improved for {cfg.patience} epochs")
            break
    print(f"best validation dE00 {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
