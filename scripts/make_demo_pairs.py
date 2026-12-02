"""Prepared pairs for the live demo, each with a known answer and a measured
success rate, so nothing shown live is a surprise.

    uv run python scripts/make_demo_pairs.py
    uv run python scripts/make_demo_pairs.py --photos ~/Pictures/trip --skip IMG_0012 IMG_0031

Two kinds of pair, all from photos M2 never saw:

    named looks   a look with a few sliders set by hand ("cool and dark") is
                  applied to photo B to make the reference. The true sliders
                  are known. Each look is tried on ``--tries`` random photo
                  pairs; the pair kept is the one whose slider error is the
                  median of those tries, so it is typical, and the number of
                  tries where M2 beat no edit is recorded with it.
    Expert C      M2's largest gain and largest loss on T2, from the results
                  table. No true sliders exist.

One named look moves only HSL sliders, which M2 does not read: it is there to
fail on purpose. Each pair is written as three PNG files (source, reference,
target) plus ``pairs.json``, which ``app/demo.py`` loads as one-click examples.
Before a pair is recorded it is run once more through the demo's own path
(8-bit PNG in, sliders out), and that score is the one stored.

The named looks are built from the FiveK test photos unless ``--photos`` names
a folder of your own photos (JPEG, PNG, TIFF or RAW). Every photo in that
folder may be drawn except those listed after ``--skip``; nothing is written
there, and the copies saved here are 512 px with no camera data. Own photos are
finished pictures, not RAW copies, which is how the demo is really used and is
harder for M2. With ``--photos`` only the named looks are written; the Expert C
pairs belong to the FiveK set.

The pairs go to ``data/demo_pairs`` (FiveK) or ``data/demo_pairs_own``
(``--photos``); the demo lists each folder that exists as a group. Git ignores
``data/``: pairs made from FiveK are MIT-Adobe FiveK photos, and your own
photos stay private unless you decide otherwise. The four pairs that ship with
the repository in ``app/examples`` were written with ``--out app/examples``
from photos we are free to publish.
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from combine_results import read_scores  # noqa: E402

from refgrade import sliders as S  # noqa: E402
from refgrade.api import apply  # noqa: E402
from refgrade.color import srgb_to_linear  # noqa: E402
from refgrade.data import ExpertPairs, PhotoStore, load_or_make_splits  # noqa: E402
from refgrade.io import load_srgb, save_srgb  # noqa: E402
from refgrade.metrics import mean_delta_e  # noqa: E402
from refgrade.model import load_model  # noqa: E402
from refgrade.pipeline import neutral_render, render  # noqa: E402

LOOKS = {  # name -> sliders in the pipeline's own units (exposure in EV, the rest -1..1)
    "Cool and dark": {"exposure": -0.7, "temperature": -0.5, "contrast": 0.4},
    "Faded": {"saturation": -0.6, "contrast": -0.4, "blacks": 0.5},
    "Warm and bright": {"exposure": 0.7, "temperature": 0.5, "saturation": 0.3},
    "Teal and orange, HSL only": {"hue_blue": -0.4, "sat_orange": 0.6, "hue_green": 0.3, "sat_blue": 0.5},
}


def describe(theta: torch.Tensor, only: list[str] | None = None) -> str:
    values = S.to_lightroom(theta)
    names = only if only is not None else [n for n in S.NAMES if values[n] != 0]
    # round(...) + 0.0 turns a tiny negative exposure into +0.00, not -0.00
    return ", ".join(f"{S.label(n)} {round(values[n], 2) + 0.0:+.2f} EV" if n == "exposure" else f"{S.label(n)} {values[n]:+d}" for n in names) or "no change"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/fivek_test/raw_512")
    parser.add_argument("--expert", default="data/fivek_test/expert_c_512")
    parser.add_argument("--results", default="results/main")
    parser.add_argument("--m2", default="runs/m2_full/best.pt")
    parser.add_argument("--out", default=None, help="default data/demo_pairs, or data/demo_pairs_own with --photos")
    parser.add_argument("--tries", type=int, default=30, help="random photo pairs each named look is tried on")
    parser.add_argument("--photos", default=None, help="a folder of your own photos to build the named looks from, in place of the FiveK test photos")
    parser.add_argument("--skip", nargs="*", default=[], help="with --photos: file names without extension to leave out, such as photos of people")
    args = parser.parse_args()

    if args.photos:  # every photo in the folder; no split file is written there
        store = PhotoStore(Path(args.photos).expanduser())
        unknown = sorted(set(args.skip) - set(store.names))
        if unknown:  # a skip that matches nothing would let that photo through unnoticed
            raise SystemExit(f"--skip names not found in {store.root}: {', '.join(unknown)}")
        names = [n for n in store.names if n not in set(args.skip)]
        origin, note = "own photos", f"Our own photos, already edited ({len(names)} to draw from). "
    else:
        store = PhotoStore(args.data)
        names = [n for n in load_or_make_splits(store.root, store.names)["test"] if n in store.paths]
        origin, note = "FiveK test photos", ""
    load = functools.lru_cache(maxsize=None)(lambda name: store.load(name)[None])  # a 26 MP JPEG takes over a second to open
    model = load_model(args.m2, "cpu")
    out = Path(args.out or ("data/demo_pairs_own" if args.photos else "data/demo_pairs"))
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    combos = [tuple(rng.sample(range(len(names)), 2)) for _ in range(args.tries)]
    pairs = []

    def record(slug: str, title: str, source, reference, target, about: str, truth: torch.Tensor | None) -> None:
        """Write the three pictures, then score M2 the way the demo will run it:
        from the 8-bit files, not from the tensors they were made from."""
        files = {}
        for kind, picture in (("source", source), ("reference", reference), ("target", target)):
            files[kind] = f"{len(pairs) + 1:02d}_{slug}_{kind}.png"
            save_srgb(picture[0], out / files[kind])
        linear = srgb_to_linear(load_srgb(out / files["source"]))[None]
        shown_reference, shown_target = load_srgb(out / files["reference"])[None], load_srgb(out / files["target"])[None]
        edited, theta = apply("m2", linear, shown_reference, model)
        before = float(mean_delta_e(neutral_render(linear), shown_target))
        after = float(mean_delta_e(edited, shown_target))
        answer = describe(theta[0], [n for n in S.NAMES if truth[S.INDEX[n]] != 0]) if truth is not None else describe(theta[0], [S.NAMES[i] for i in torch.argsort(-S.normalise(theta[0]).abs())[:3]])
        pairs.append({"title": title, "about": about, "photos": origin, **files, "true_sliders": None if truth is None else describe(truth),
                      "m2_answer": answer, "dE00_unedited": round(before, 2), "dE00_after_m2": round(after, 2)})
        print(f"{title}\n   {about}\n   M2 answers: {answer}\n   ΔE00 to the target: {before:.1f} unedited, {after:.1f} after M2\n")

    # ---- named looks ---------------------------------------------------------
    for title, values in LOOKS.items():
        theta = S.from_dict(values)[None]
        active = theta[0] != 0
        before, after, errors = [], [], []
        for a, b in combos:
            photo_a, photo_b = load(names[a]), load(names[b])
            target = render(photo_a, theta)
            edited, answer = apply("m2", photo_a, render(photo_b, theta), model)
            before.append(float(mean_delta_e(neutral_render(photo_a), target)))
            after.append(float(mean_delta_e(edited, target)))
            errors.append(float((S.normalise(answer[0]) - S.normalise(theta[0])).abs()[active].mean()))
        before, after = np.array(before), np.array(after)
        a, b = combos[int(np.argsort(errors)[len(errors) // 2])]  # the try with the median slider error
        photo_a, photo_b = load(names[a]), load(names[b])
        wins = int((after < before).sum())
        print(f"{title}: over {len(combos)} tries, mean ΔE00 {before.mean():.2f} unedited, {after.mean():.2f} after M2; M2 closer in {wins}")
        about = (f"{note}True sliders: {describe(theta[0])}. Tried on {len(combos)} random photo pairs: M2 was closer to the target than "
                 f"the unedited photo in {wins}. This pair has the median slider error of those tries.")
        record(title.lower().replace(",", "").replace(" ", "_"), title, neutral_render(photo_a), render(photo_b, theta), render(photo_a, theta), about, theta[0])

    # ---- Expert C: the largest gain and the largest loss on T2 --------------
    order = []
    if not args.photos:
        scores = read_scores(Path(args.results) / "t2")
        gain = scores["none"]["dE00"] - scores["m2"]["dE00"]
        expert = ExpertPairs(store, args.expert, names)
        order = [("Expert C, M2's best pair", np.argsort(-gain)), ("Expert C, M2's worst pair", np.argsort(gain))]
    for title, order in order:
        for i in order:
            item = expert[int(i)]
            linear, target = item["linear"][None], item["target"][None]
            if (linear.shape[2] > linear.shape[3]) == (target.shape[2] > target.shape[3]):  # skip the one rotated expert edit
                break
        if target.shape[-2:] != linear.shape[-2:]:
            target = F.interpolate(target, size=linear.shape[-2:], mode="bilinear", antialias=True, align_corners=False)
        about = (f"The reference is Expert C's edit of another photo; the target is Expert C's edit of this one. No true sliders exist. "
                 f"T2 case {int(i)}: of 500 such pairs M2 was closer than the unedited photo in {int((gain > 0).sum())}.")
        record(title.lower().replace(",", "").replace("'", "").replace(" ", "_"), title, neutral_render(linear), item["reference"][None], target, about, None)

    (out / "pairs.json").write_text(json.dumps(pairs, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs written to {out}/")


if __name__ == "__main__":
    main()
