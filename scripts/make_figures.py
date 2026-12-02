"""Figures for the slides, drawn from the results tables and the test photos.

    uv run python scripts/make_figures.py                     # every figure
    uv run python scripts/make_figures.py --only results      # charts only, needs no photos

Groups for ``--only``:

    results        bars against no edit, M2 case by case, per-slider heatmaps
    dataset        a sample triplet per test, what a "look" is, RAW against Expert C
    preprocessing  P1 (Gaussian pyramid, Lab) and P2 (sensor noise, bilateral filter)
    errormaps      every method on one case per test, with dE00 maps
    cases          M2's three largest gains, three largest losses, three typical cases

Charts read ``results/main`` (see combine_results.py). Photo figures rebuild test
cases from the test photos and stop if a case does not score what the table says,
so a figure cannot show a case the table did not measure. Cases are picked by
rule from the per-image scores, never by eye; ``captions.md`` in the output
folder says which rule and which cases.

The output folder defaults to ``outputs/figures``, which git ignores: most
figures contain MIT-Adobe FiveK photos.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from combine_results import bootstrap_interval, read_scores  # noqa: E402

from refgrade import sliders as S  # noqa: E402
from refgrade.api import apply  # noqa: E402
from refgrade.color import srgb_to_lab  # noqa: E402
from refgrade.data import ExpertPairs, PhotoStore, SyntheticTriplets, load_or_make_splits, render_triplets  # noqa: E402
from refgrade.io import load_srgb, to_uint8  # noqa: E402
from refgrade.metrics import delta_e_map  # noqa: E402
from refgrade.model import load_model  # noqa: E402
from refgrade.pipeline import neutral_render  # noqa: E402
from refgrade.preprocess import add_sensor_noise, bilateral_filter, naive_subsample, pyramid_downsample  # noqa: E402

GROUPS = ("results", "dataset", "preprocessing", "errormaps", "cases")

# One palette for every chart: text inks, hairlines, two series hues, one
# sequential ramp for magnitude and a blue-grey-red ramp for better/worse.
INK, INK2, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f29a9a", "#c62f30"])

ROWS = [  # id in results/main -> (ID, short description)
    ("b0", "B0", "Reinhard transfer"),
    ("m1", "M1", "optimisation"),
    ("m2", "M2", "network"),
    ("a1", "A1", "θ-loss only"),
    ("a2", "A2", "M2 refined by M1"),
    ("a3", "A3", "L2 θ-loss"),
    ("a1+a3", "A1+A3", "θ-loss only, L2"),
]
TESTS = {"t1": "T1 synthetic", "t2": "T2 Expert C"}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "savefig.dpi": 200,
        }
    )


class Book:
    """Saves figures and collects their captions."""

    def __init__(self, out: Path):
        self.out, self.captions = out, []
        out.mkdir(parents=True, exist_ok=True)

    def save(self, fig, name: str, caption: str) -> None:
        fig.savefig(self.out / name, facecolor="white", bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        self.captions.append((name, caption))
        print(f"wrote {self.out / name}")

    def write_captions(self) -> None:
        path, known = self.out / "captions.md", {}
        if path.exists():  # keep captions of groups not drawn in this run
            for block in path.read_text().split("\n## ")[1:]:
                name, _, text = block.partition("\n")
                known[name.strip()] = text.strip()
        known.update(dict(self.captions))
        lines = ["# Figures", "", "Made by `scripts/make_figures.py`. Case numbers are rows of `results/main/*/per_image.csv`.", ""]
        for name in sorted(known):
            lines += [f"## {name}", "", known[name], ""]
        path.write_text("\n".join(lines))
        print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Charts from the tables
# ---------------------------------------------------------------------------
def figure_bars(results: Path, book: Book) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True, sharey=True)
    for ax, (test, title) in zip(axes, TESTS.items()):
        scores = read_scores(results / test)
        floor = scores["none"]["dE00"]
        rows = [r for r in ROWS if r[0] in scores]
        for y, (key, _, _) in enumerate(rows):
            diff = scores[key]["dE00"] - floor
            low, high = bootstrap_interval(diff, resamples=2000)
            same = max(abs(low), abs(high)) < 0.005
            colour = GRAY if same else BLUE if high < 0 else RED if low > 0 else GRAY
            ax.barh(y, diff.mean(), height=0.56, color=colour, zorder=2)
            if not same:
                ax.plot([low, high], [y, y], color=INK, lw=1.1, zorder=3)
            text = "0.00, never edits" if same else f"{diff.mean():+.2f}"
            end = max(high, 0) if diff.mean() >= 0 else min(low, 0)
            ax.text(end + (0.2 if diff.mean() >= 0 else -0.2), y, text, va="center", ha="left" if diff.mean() >= 0 else "right", fontsize=9.5)
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        ax.set_yticks(range(len(rows)), [f"{ident}  {desc}" for _, ident, desc in rows], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}: no edit scores {floor.mean():.2f}")
        ax.set_xlabel("mean ΔE00 difference from no edit, same cases (95% interval)")
    axes[0].set_xlim(-4.2, 8.6)
    axes[0].invert_yaxis()  # the two panels share the axis: B0 on top in both
    fig.legend(
        handles=[Patch(color=BLUE, label="closer to the target than no edit"), Patch(color=RED, label="further from the target than no edit")],
        loc="lower center", ncols=2, bbox_to_anchor=(0.5, -0.07),
    )
    fig.tight_layout()
    book.save(
        fig, "results_against_no_edit.png",
        "Each method against leaving the photo alone: mean ΔE00 difference on the same cases, with a 95% bootstrap interval. "
        "Left of zero is better. Only the learned models beat no edit, and only on the synthetic test.",
    )


def figure_per_case(results: Path, book: Book) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    notes = []
    backing = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3}
    for ax, (test, title) in zip(axes, TESTS.items()):
        scores = read_scores(results / test)
        x, y = scores["none"]["dE00"], scores["m2"]["dE00"]
        top = float(np.ceil(max(x.max(), y.max()) / 5) * 5)
        ax.plot([0, top], [0, top], color=INK2, lw=1, zorder=1)
        ax.scatter(x, y, s=9, color=BLUE, alpha=0.35, linewidths=0, zorder=2)
        ax.set(xlim=(0, top), ylim=(0, top), aspect="equal")
        ax.set_xlabel("ΔE00 of the unedited photo: how strong the look is")
        ax.set_ylabel("ΔE00 after M2")
        better = 100 * (y < x).mean()
        ax.text(0.97, 0.05, f"below the line, M2 is closer\n{better:.0f}% of cases", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, bbox=backing)
        ax.text(0.04, 0.95, f"above the line, M2 is further\n{100 - better:.0f}% of cases", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, bbox=backing)
        ax.set_title(f"{title}, {len(x):,} cases")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        quarter = np.quantile(x, [0.25, 0.75])
        weak, strong = x <= quarter[0], x > quarter[1]
        notes.append(
            f"{title}: on the quarter of cases with the weakest look M2 moves ΔE00 from {x[weak].mean():.1f} to {y[weak].mean():.1f}; "
            f"on the quarter with the strongest look, from {x[strong].mean():.1f} to {y[strong].mean():.1f}."
        )
    fig.tight_layout()
    book.save(fig, "results_m2_per_case.png", "One dot per test case: M2 against leaving the photo alone. M2 helps when the look is strong and hurts when it is subtle. " + " ".join(notes))


def figure_heatmaps(results: Path, book: Book) -> None:
    order = [key for key, _, _ in ROWS]
    idents = {key: ident for key, ident, _ in ROWS}
    specs = [
        ("per_slider_mae.csv", "per_slider_mae.png", "θ-MAE per slider on T1 (normalised units; answering zero scores about 0.25)", 0.2, 0.6,
         "Mean absolute slider error on T1. A1 answers zero everywhere, so its row is the score of doing nothing: about 0.25. "
         "No model is clearly below it, because half of all true slider values are exactly zero and this error rewards answering zero."),
        ("per_slider_corr.csv", "per_slider_corr.png", "Correlation between predicted and true slider on T1 (1 is perfect, 0 is no relation)", 0.0, 0.8,
         "Does a predicted slider move with the true one? The networks follow exposure, white balance, contrast, blacks and saturation "
         "(0.5 to 0.7) and barely follow the 16 HSL sliders; the L2 loss (A3, A1+A3) lifts HSL from none to weak. A1 is left out: its output never moves, so it has no correlation."),
    ]
    for source, name, title, vmin, vmax, caption in specs:
        with (results / "t1" / source).open() as f:
            header, *lines = list(csv.reader(f))
        table = {line[0]: [float(v) if v else np.nan for v in line[1:]] for line in lines}
        rows = [k for k in order if k in table and not np.isnan(table[k]).any()]  # A1 has blanks: it never moves
        values = np.array([table[k] for k in rows])
        fig, ax = plt.subplots(figsize=(13.5, 0.52 * len(rows) + 2.3))
        cmap = SEQUENTIAL.with_extremes(bad="#f3f3f3")
        image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for y in range(len(rows)):
            for x in range(values.shape[1]):
                v = values[y, x]
                dark = not np.isnan(v) and (v - vmin) / (vmax - vmin) > 0.55
                ax.text(x, y, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
        ax.set_xticks(range(len(header) - 1), [S.label(n) for n in header[1:]], rotation=55, ha="right", color=INK)
        ax.set_yticks(range(len(rows)), [idents[k] for k in rows], color=INK)
        ax.tick_params(length=0)
        for edge in (9.5, 17.5):  # global sliders | HSL hue | HSL saturation
            ax.axvline(edge, color="white", lw=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.018, pad=0.012).outline.set_visible(False)
        fig.tight_layout()
        book.save(fig, name, caption)


# ---------------------------------------------------------------------------
# Test cases, rebuilt exactly as scripts/evaluate.py builds them
# ---------------------------------------------------------------------------
class Bench:
    def __init__(self, args):
        self.store = PhotoStore(args.data)
        self.names = [n for n in load_or_make_splits(self.store.root, self.store.names)["test"] if n in self.store.paths]
        self.t1 = SyntheticTriplets(self.store, self.names, per_photo=4, size=256, augment=False, seed=1234)
        self.t2 = ExpertPairs(self.store, args.expert, self.names)
        self.expert_root = Path(args.expert)
        self.models = {"m2": load_model(args.m2, "cpu"), "a3": load_model(args.a3, "cpu")}
        self.scores = {test: read_scores(Path(args.results) / test) for test in TESTS}
        # The case shown for each test in the triplet and error-map figures:
        # a fairly strong synthetic look (75th percentile) and the median expert pair.
        self.shown = {
            "t1": args.t1_case if args.t1_case is not None else int(np.argsort(self.scores["t1"]["none"]["dE00"])[int(0.75 * len(self.t1))]),
            "t2": args.t2_case if args.t2_case is not None else int(np.argsort(self.scores["t2"]["none"]["dE00"])[len(self.t2) // 2]),
        }

    def aligned(self, test: str, i: int) -> bool:
        """False for a T2 pair whose expert edit is turned 90 degrees from the
        RAW photo (one test photo, a3401): its score compares rotated images."""
        if test == "t1":
            return True
        raw, edit = self.store.load(self.t2.names[i]), load_srgb(self.t2.expert[self.t2.names[i]])
        return (raw.shape[1] > raw.shape[2]) == (edit.shape[1] > edit.shape[2])

    def case(self, test: str, i: int) -> dict:
        if test == "t1":
            item = self.t1[i]
            case = render_triplets({k: v[None] for k, v in item.items()}, "cpu")
            case["other"] = neutral_render(item["other"][None])
        else:
            item = self.t2[i]
            linear, target = item["linear"][None], item["target"][None]
            if target.shape[-2:] != linear.shape[-2:]:
                target = F.interpolate(target, size=linear.shape[-2:], mode="bilinear", antialias=True, align_corners=False)
            partner = self.t2.names[self.t2.partner[i]]
            case = {"linear": linear, "source": neutral_render(linear), "reference": item["reference"][None], "target": target,
                    "other": neutral_render(self.store.load(partner)[None])}
        case.update(test=test, index=i, label=f"{TESTS[test]}, case {i}")
        return case

    def run(self, method: str, case: dict, strict: bool = True) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """Edited photo, sliders and dE00 to the target. The score must agree
        with the results table; for the optimiser, which is not bit-identical
        across machines, a difference is reported instead of stopping."""
        if method == "none":
            image, theta = case["source"], None
        else:
            model = self.models["a3" if method == "a3" else "m2"]
            image, theta = apply("m2" if method == "a3" else method, case["linear"], case["reference"], model)
        score = float(delta_e_map(image, case["target"]).mean())
        table = float(self.scores[case["test"]][method]["dE00"][case["index"]])
        if abs(score - table) > 0.05:
            message = f"{case['label']}, {method}: scores {score:.3f} here, {table:.3f} in the table"
            if strict and method in ("none", "m2", "a3"):
                raise SystemExit(message + "; the photos or checkpoints do not match the ones that were evaluated")
            print("note: " + message)
        return image, None if theta is None else theta[0], score

    def pick(self, test: str, rule: str, n: int) -> list[int]:
        """Cases by M2's gain over no edit: the largest gains, the largest
        losses, or the ones nearest the median. One case per source photo."""
        scores = self.scores[test]
        gain = scores["none"]["dE00"] - scores["m2"]["dE00"]
        order = {"gain": np.argsort(-gain), "loss": np.argsort(gain), "typical": np.argsort(np.abs(gain - np.median(gain)))}[rule]
        chosen, photos = [], set()
        for i in order:
            photo = int(i) // (self.t1.per_photo if test == "t1" else 1)
            if photo not in photos and self.aligned(test, int(i)):
                chosen.append(int(i))
                photos.add(photo)
            if len(chosen) == n:
                break
        return chosen


def show(ax, image: torch.Tensor, title: str | None = None) -> None:
    ax.imshow(to_uint8(image[0] if image.dim() == 4 else image))
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9.5, fontweight="normal")


def slider_text(theta: torch.Tensor, which: list[int] | None = None, top: int = 3) -> tuple[str, list[int]]:
    """The named sliders (or the ``top`` largest) in Lightroom units."""
    which = which if which is not None else torch.argsort(-S.normalise(theta).abs())[:top].tolist()
    values = S.to_lightroom(theta)
    parts = [f"{S.label(S.NAMES[i])} {values[S.NAMES[i]]:+.2f} EV" if S.NAMES[i] == "exposure" else f"{S.label(S.NAMES[i])} {values[S.NAMES[i]]:+d}" for i in which]
    return ", ".join(parts), which


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def figure_triplets(bench: Bench, book: Book) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.0), gridspec_kw={"hspace": 0.42, "wspace": 0.05})
    rows = (
        ("t1", ("Photo A, unedited: the source I", "Photo B, unedited", "Reference R = E(B; θ)", "Target = E(A; θ)")),
        ("t2", ("Photo A, unedited: the source I", "Photo B, unedited", "Reference R = Expert C's edit of B", "Target = Expert C's edit of A")),
    )
    for row, (test, titles) in zip(axes, rows):
        case = bench.case(test, bench.shown[test])
        for ax, key, title in zip(row, ("source", "other", "reference", "target"), titles):
            show(ax, case[key], title)
            ax.set_anchor("N")
        if test == "t1":
            theta = case["theta"][0]
            active = [i for i in range(S.NUM_SLIDERS) if theta[i] != 0]
            text, _ = slider_text(theta, top=4)
            heading = f"T1, synthetic: one random θ is applied to both photos. Here {len(active)} of 26 sliders moved; the largest are {text}."
        else:
            heading = "T2, Expert C: the look is whatever the expert did to each photo. No true sliders exist, and the two edits need not match."
        row[0].text(0, 1.16, heading, transform=row[0].transAxes, fontsize=10.5, fontweight="bold")
    book.save(fig, "dataset_triplets.png",
              f"One test case from each test: T1 case {bench.shown['t1']} (the 75th percentile of look strength) and T2 case {bench.shown['t2']} (the median). "
              "The model sees only the source and the reference; the target is what its answer is scored against.")


def figure_looks(bench: Bench, book: Book) -> None:
    generator = torch.Generator().manual_seed(0)
    theta = S.sample_theta(80000, 0.5, generator=generator)
    exposure = theta[:, S.INDEX["exposure"]].numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    edges = np.linspace(-1.5, 1.5, 32)
    share = np.histogram(exposure, edges)[0] / len(exposure) * 100
    ax.bar((edges[:-1] + edges[1:]) / 2, share, width=np.diff(edges) * 0.86, color=BLUE)
    zero = 100 * (exposure == 0).mean()
    ax.annotate(f"{zero:.0f}% of triplets leave\nexposure at exactly 0", xy=(0.06, share.max()), xytext=(0.45, share.max() * 0.82), fontsize=9.5,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xlabel("sampled exposure (EV)")
    ax.set_ylabel("share of 80,000 training triplets (%)")
    ax.set_title("A slider is untouched half the time")
    ax = axes[1]
    edges = np.linspace(0, 45, 46)
    for test, colour in (("t1", BLUE), ("t2", ORANGE)):
        d = bench.scores[test]["none"]["dE00"]
        ax.stairs(np.histogram(d, edges)[0] / len(d) * 100, edges, color=colour, lw=2, fill=True, alpha=0.12)
        ax.stairs(np.histogram(d, edges)[0] / len(d) * 100, edges, color=colour, lw=2, label=f"{TESTS[test]} (mean {d.mean():.1f})")
    ax.set_xlabel("ΔE00 between the unedited photo and its target")
    ax.set_ylabel("share of test cases (%)")
    ax.set_title("How far a look moves a photo")
    ax.legend(loc="upper right")
    for ax in axes:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    book.save(fig, "dataset_looks.png",
              "Left: every slider is active with probability 0.5 and uniform over its range when active, so half of all true values are exactly zero. "
              "That point mass is why an L1 θ-loss settles on zero (A1) and why θ-MAE rewards answering zero. "
              "Right: Expert C moves a photo further than a synthetic look does, which is part of why T2 is harder.")


def figure_raw_vs_expert(bench: Bench, book: Book) -> None:
    light = {"raw": np.zeros(50), "expert": np.zeros(50)}
    chroma = {"raw": np.zeros(50), "expert": np.zeros(50)}
    l_edges, c_edges = np.linspace(0, 100, 51), np.linspace(0, 80, 51)
    for name in bench.t2.names:
        for key, srgb in (("raw", neutral_render(bench.store.load(name))), ("expert", load_srgb(bench.t2.expert[name]))):
            small = F.interpolate(srgb[None], size=(96, 96), mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
            lab = srgb_to_lab(small)[0]
            light[key] += np.histogram(lab[0].numpy(), l_edges)[0]
            chroma[key] += np.histogram(torch.hypot(lab[1], lab[2]).numpy(), c_edges)[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    labels = {"raw": ("RAW, unedited", BLUE), "expert": ("Expert C's edit", ORANGE)}
    means = {}
    for ax, hist, edges, xlabel, title in ((axes[0], light, l_edges, "lightness L*", "Expert C brightens"), (axes[1], chroma, c_edges, "chroma C* (colourfulness)", "Expert C adds colour")):
        for key, (label, colour) in labels.items():
            share = hist[key] / hist[key].sum() * 100
            mean = float((share * (edges[:-1] + edges[1:]) / 2).sum() / 100)
            means[(xlabel, key)] = mean
            ax.stairs(share, edges, color=colour, lw=2, fill=True, alpha=0.12)
            ax.stairs(share, edges, color=colour, lw=2, label=f"{label} (mean {mean:.0f})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("share of pixels (%)")
        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    book.save(fig, "dataset_raw_vs_expert.png",
              f"Pixels of the {len(bench.t2)} test photos, before and after Expert C. Mean lightness goes from {means[('lightness L*', 'raw')]:.0f} to "
              f"{means[('lightness L*', 'expert')]:.0f} and mean chroma from {means[('chroma C* (colourfulness)', 'raw')]:.0f} to "
              f"{means[('chroma C* (colourfulness)', 'expert')]:.0f}: the expert's edit is mostly a brighter, more colourful render of the RAW file.")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def _crop(image: torch.Tensor, top: int, left: int, size: int) -> torch.Tensor:
    return image[..., top : top + size, left : left + size]


def figure_p1(bench: Bench, book: Book) -> None:
    # The photo and the patch where skipping the blur changes most; chosen by
    # that number among the first 60 test photos, so the effect is visible.
    best = (0.0, None)
    for name in bench.names[:60]:
        linear = bench.store.load(name)
        naive, smooth = naive_subsample(linear, 128), pyramid_downsample(linear, 128)
        h, w = min(naive.shape[1], smooth.shape[1]), min(naive.shape[2], smooth.shape[2])
        gap = (neutral_render(naive[:, :h, :w]) - neutral_render(smooth[:, :h, :w])).abs().mean(0)
        local = F.avg_pool2d(gap[None, None], 32, stride=8)[0, 0]
        if float(local.max()) > best[0]:
            y, x = divmod(int(local.argmax()), local.shape[1])
            best = (float(local.max()), (name, y * 8, x * 8, h, w))
    name, top, left, h, w = best[1]
    linear = bench.store.load(name)
    full = neutral_render(linear)
    naive = neutral_render(naive_subsample(linear, 128)[:, :h, :w])
    smooth = neutral_render(pyramid_downsample(linear, 128)[:, :h, :w])
    lab = srgb_to_lab(smooth[None])[0]
    scale = full.shape[1] / h

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    show(axes[0, 0], full, f"A test photo, {full.shape[2]} px wide")
    axes[0, 0].add_patch(Rectangle((left * scale, top * scale), 32 * scale, 32 * scale, fill=False, ec="white", lw=1.6))
    show(axes[0, 1], _crop(full, int(top * scale), int(left * scale), int(32 * scale)), "The marked patch, as shot")
    for ax, image, title in ((axes[0, 2], naive, "Every 4th pixel, no blur"), (axes[0, 3], smooth, "P1: blur, then halve, twice")):
        ax.imshow(to_uint8(_crop(image, top, left, 32)), interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontsize=9.5, fontweight="normal")
    show(axes[1, 0], smooth, f"After P1, {smooth.shape[2]} px wide")
    axes[1, 1].imshow(lab[0].numpy(), cmap="gray", vmin=0, vmax=100)
    axes[1, 1].set_title("L*: lightness", fontsize=9.5, fontweight="normal")
    for ax, channel, title in ((axes[1, 2], lab[1], "a*: green (blue) to red"), (axes[1, 3], lab[2], "b*: blue to yellow (red)")):
        limit = max(20.0, float(channel.abs().quantile(0.99)))
        ax.imshow(channel.numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(title, fontsize=9.5, fontweight="normal")
    for ax in axes[1, 1:]:
        ax.set_axis_off()
    fig.tight_layout()
    book.save(fig, "preprocessing_p1.png",
              f"P1 on test photo {name}. Top: shrinking by keeping every 4th pixel turns fine texture into speckle and jagged edges; blurring before each halving "
              "(a 5-tap binomial kernel) does not. The patch is where the two differ most among the first 60 test photos. "
              "Bottom: the Lab channels the losses and ΔE00 are computed in. In the a* and b* panels grey is neutral.")


def figure_p2(bench: Bench, book: Book) -> None:
    name = bench.names[len(bench.names) // 2]
    linear = bench.store.load(name)
    generator = torch.Generator().manual_seed(0)
    clean = neutral_render(linear)
    noisy = neutral_render(add_sensor_noise(linear, 1e-2, 1e-2, generator=generator))
    filtered = bilateral_filter(noisy)
    # The 96 px patch where the noise shows most: the flattest part of the clean photo.
    grey = clean.mean(0, keepdim=True)[None]
    rough = F.avg_pool2d((grey - F.avg_pool2d(grey, 5, stride=1, padding=2)).abs(), 96, stride=16)[0, 0]
    top, left = (int(v) * 16 for v in divmod(int(rough.argmin()), rough.shape[1]))
    error = {key: float(delta_e_map(image, clean).mean()) for key, image in (("noisy", noisy), ("filtered", filtered))}

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    for ax, image, title in ((axes[0], clean, "Clean reference"), (axes[1], noisy, f"With sensor noise: ΔE00 {error['noisy']:.1f}"),
                             (axes[2], filtered, f"P2: bilateral filter: ΔE00 {error['filtered']:.1f}")):
        ax.imshow(to_uint8(_crop(image, top, left, 96)), interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, fontsize=9.5, fontweight="normal")
    ax = axes[3]
    middle = float(srgb_to_lab(_crop(clean, top, left, 96)[None])[0, 0].mean())
    edges = np.linspace(max(0.0, middle - 22), middle + 22, 45)
    for image, label, colour in ((clean, "clean", BLUE), (noisy, "noisy", ORANGE), (filtered, "filtered", AQUA)):
        lightness = srgb_to_lab(_crop(image, top, left, 96)[None])[0, 0].numpy().ravel()
        ax.stairs(np.histogram(lightness, edges)[0] / lightness.size * 100, edges, color=colour, lw=2, label=f"{label} (spread {lightness.std():.1f})")
    ax.set_xlabel("lightness L* in the patch")
    ax.set_ylabel("share of pixels (%)")
    ax.set_title("Noise widens the histogram", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    book.save(fig, "preprocessing_p2.png",
              f"P2 on test photo {name}, the flattest 96 px patch. Poisson-Gaussian noise (shot 0.01, read 0.01, a clearly noisy high-ISO frame) is added to the "
              "linear photo; training uses it as augmentation on the reference. The bilateral filter (σ 2 px in space, 0.1 in colour) averages flat areas and keeps edges; "
              "M1 applies it before measuring colour statistics. ΔE00 is against the clean photo, over the whole image.")


# ---------------------------------------------------------------------------
# Methods side by side, and M2's best, worst and typical cases
# ---------------------------------------------------------------------------
def blocks(fig, count: int, rows: int, columns: int, heading: float = 0.2):
    """Lay a figure out as ``count`` blocks, each a heading strip above
    ``rows`` rows of pictures. Pictures sit at the top of their cell, so
    portrait and landscape photos line up. Yields (heading axes, picture axes)."""
    outer = fig.add_gridspec(count, 1, hspace=0.1)
    for b in range(count):
        inner = outer[b].subgridspec(1 + rows, columns, height_ratios=[heading] + [1] * rows, hspace=0.22, wspace=0.06)
        head = fig.add_subplot(inner[0, :])
        head.set_axis_off()
        axes = np.array([[fig.add_subplot(inner[1 + r, c]) for c in range(columns)] for r in range(rows)])
        for ax in axes.ravel():
            ax.set_anchor("N")
            ax.set_axis_off()
        yield head, axes


def error_map(ax, edited: torch.Tensor, case: dict, title: str):
    image = ax.imshow(delta_e_map(edited[0], case["target"][0]).numpy(), cmap=SEQUENTIAL, vmin=0, vmax=30)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9.5, fontweight="normal")
    return image


def colour_scale(fig, image, axes) -> None:
    bar = fig.colorbar(image, ax=axes, fraction=0.012, pad=0.012, extend="max")
    bar.set_label("ΔE00 per pixel against the target")
    bar.outline.set_visible(False)


def figure_error_maps(bench: Bench, book: Book) -> None:
    methods = [("none", "No edit"), ("b0", "B0 Reinhard"), ("m1", "M1 optimisation"), ("m2", "M2 network"), ("a2", "A2: M2 refined by M1"), ("a3", "A3: L2 θ-loss")]
    fig = plt.figure(figsize=(15.5, 10.8))
    image, drawn = None, []
    for (head, axes), test in zip(blocks(fig, 2, 2, 7, heading=0.1), TESTS):
        case = bench.case(test, bench.shown[test])
        head.text(0, 0.5, case["label"], fontsize=11.5, fontweight="bold", va="center")
        show(axes[0, 0], case["reference"], "Reference")
        show(axes[1, 0], case["target"], "Target")
        for column, (method, title) in enumerate(methods, start=1):
            edited, _, score = bench.run(method, case, strict=False)
            show(axes[0, column], edited, title)
            image = error_map(axes[1, column], edited, case, f"mean ΔE00 {score:.1f}")
        drawn += list(axes.ravel())
    colour_scale(fig, image, drawn)
    book.save(fig, "error_maps.png",
              f"Every method on one case per test: T1 case {bench.shown['t1']} (75th percentile of look strength) and T2 case {bench.shown['t2']} (the median). "
              "Top rows: what each method produced. Bottom rows: where it differs from the target, darker is worse. "
              "M1 and A2 are run again on this machine, so their score can differ slightly from the table.")


def figure_cases(bench: Bench, book: Book, rule: str, name: str, heading: str, caption: str) -> None:
    picks = [("t1", i) for i in bench.pick("t1", rule, 2)] + [("t2", i) for i in bench.pick("t2", rule, 1)]
    headers = ("Source, unedited", "Reference", "M2's edit", "Target", "ΔE00 map of M2's edit")
    fig = plt.figure(figsize=(14, 12.2))
    image, drawn, listed = None, [], []
    for (head, axes), (test, index) in zip(blocks(fig, 3, 1, 5, heading=0.17), picks):
        case = bench.case(test, index)
        _, _, before = bench.run("none", case)
        edited, theta, after = bench.run("m2", case)
        for ax, picture, header in zip(axes[0], (case["source"], case["reference"], edited, case["target"]), headers):
            show(ax, picture, header)
        image = error_map(axes[0, 4], edited, case, headers[4])
        if "theta" in case:
            truth, which = slider_text(case["theta"][0])
            detail = f"Largest true sliders: {truth}.   M2 answered: {slider_text(theta, which)[0]}."
        else:
            detail = f"M2's largest sliders: {slider_text(theta)[0]}. An expert edit has no true sliders."
        head.text(0, 0.72, f"{case['label']}:  ΔE00 to the target is {before:.1f} unedited and {after:.1f} after M2", fontsize=11.5, fontweight="bold", va="center")
        head.text(0, 0.2, detail, fontsize=9.5, color=INK2, va="center")
        drawn += list(axes.ravel())
        listed.append(f"{case['label']} ({before:.1f} to {after:.1f})")
    fig.suptitle(heading, x=0.125, y=0.93, ha="left", fontsize=14, fontweight="bold")
    colour_scale(fig, image, drawn)
    book.save(fig, name, caption + " Cases: " + "; ".join(listed) + ".")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--results", default="results/main")
    parser.add_argument("--data", default="data/fivek_test/raw_512", help="test photos (the 512 px cache)")
    parser.add_argument("--expert", default="data/fivek_test/expert_c_512")
    parser.add_argument("--m2", default="runs/m2_full/best.pt")
    parser.add_argument("--a3", default="runs/m2_l2/best.pt")
    parser.add_argument("--out", default="outputs/figures")
    parser.add_argument("--t1-case", type=int, default=None, help="T1 case for the triplet and error-map figures (default: by rule)")
    parser.add_argument("--t2-case", type=int, default=None, help="T2 case for the same two figures")
    args = parser.parse_args()

    style()
    torch.manual_seed(0)
    book, results = Book(Path(args.out)), Path(args.results)
    if "results" in args.only:
        figure_bars(results, book)
        figure_per_case(results, book)
        figure_heatmaps(results, book)
    if set(args.only) - {"results"}:
        bench = Bench(args)
        if "dataset" in args.only:
            figure_triplets(bench, book)
            figure_looks(bench, book)
            figure_raw_vs_expert(bench, book)
        if "preprocessing" in args.only:
            figure_p1(bench, book)
            figure_p2(bench, book)
        if "errormaps" in args.only:
            figure_error_maps(bench, book)
        if "cases" in args.only:
            figure_cases(bench, book, "gain", "cases_success.png", "Where M2 helps most",
                         "M2's largest gains over leaving the photo alone: the two largest of 2,000 on T1 and the largest of 500 on T2. These are the best cases, not typical ones.")
            figure_cases(bench, book, "loss", "cases_failure.png", "Where M2 hurts most",
                         "M2's largest losses against leaving the photo alone: the two largest of 2,000 on T1 and the largest of 500 on T2. "
                         "The true look is subtle and the reference shows a different scene; M2 reads the difference between the scenes as an edit.")
            figure_cases(bench, book, "typical", "cases_typical.png", "What M2 typically does",
                         "The cases nearest M2's median gain: two on T1 and one on T2.")
    book.write_captions()


if __name__ == "__main__":
    main()
