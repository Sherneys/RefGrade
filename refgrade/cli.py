"""Command line: grade one photo from a reference.

    refgrade my_photo.jpg reference.jpg --method m1 --out outputs/demo

Writes the edited photo, the slider values (JSON) and a Lightroom preset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import sliders as S
from .api import METHOD_LABELS, METHODS, grade, pick_device
from .io import load_linear, load_srgb, save_srgb
from .model import load_model
from .optimize import M1Config
from .xmp import save_xmp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="refgrade", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="the photo to edit (JPEG/PNG/TIFF or RAW)")
    parser.add_argument("reference", help="an image with the look you want (any scene)")
    parser.add_argument("--method", choices=METHODS, default="m1")
    parser.add_argument("--checkpoint", default="runs/m2_full/best.pt", help="trained M2 weights (for m2 / a2)")
    parser.add_argument("--out", default="outputs/refgrade", help="output folder")
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    parser.add_argument("--l1", type=float, default=M1Config.l1, help="M1 sparsity weight: higher gives fewer, gentler sliders")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    model = None
    if args.method in ("m2", "a2"):
        if not Path(args.checkpoint).exists():
            parser.error(f"{args.method} needs trained weights, but {args.checkpoint} does not exist (train with scripts/train_m2.py)")
        model = load_model(args.checkpoint, device)

    result = grade(load_linear(args.source), load_srgb(args.reference), args.method, model=model, m1=M1Config(l1=args.l1), device=device)

    out = Path(args.out)
    save_srgb(result.image, out / "edited.jpg")
    print(f"{METHOD_LABELS[args.method]}  ({result.seconds:.2f} s)")
    print(f"edited photo  -> {out / 'edited.jpg'}")
    if result.theta is None:
        print("B0 transfers pixels only: there are no slider values or preset to export.")
        return
    (out / "sliders.json").write_text(json.dumps({"method": args.method, "theta": S.to_dict(result.theta), "lightroom": S.to_lightroom(result.theta)}, indent=2))
    save_xmp(result.theta, out / "preset.xmp", name=f"RefGrade {Path(args.reference).stem}")
    print(f"slider values -> {out / 'sliders.json'}")
    print(f"preset        -> {out / 'preset.xmp'}")
    print()
    print(S.format_table(result.theta))


if __name__ == "__main__":
    main()
