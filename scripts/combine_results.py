"""Build the main results table: the first run's rows plus the L2 models.

The table keeps M2, A1 and A2 as the brief defines them (L1 theta-loss) and adds
the two L2 models as a third adjustment:

    A3      M2 trained with an L2 theta-loss
    A1+A3   theta-loss only, and that loss is L2

It runs no model. It reads the per-image scores two evaluations already wrote
and joins them, which is only valid if both scored the same cases, so it stops
if their no-edit rows differ.

    uv run python scripts/combine_results.py t1
    uv run python scripts/combine_results.py t2

Reads ``results/<test>`` and ``results/l2/<test>``; writes ``results/main/<test>``:
``summary.md``, ``per_image.csv``, and for T1 the two per-slider tables.
"Against no edit" is the mean dE00 difference on the same cases with a 95%
bootstrap interval over cases; negative is better. A second, short table sets
each adjustment against M2 in the same way.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = ("dE00", "PSNR", "SSIM", "LPIPS", "theta_MAE", "seconds")
BASE_ROWS = {  # method in the first run's files -> (id, label)
    "none": ("-", "No edit (source as is)"),
    "b0": ("B0", "Reinhard colour transfer (classical baseline)"),
    "m1": ("M1", "Classical optimisation of theta"),
    "m2": ("M2", "Deep-learning regressor, full loss"),
    "a1": ("A1", "Adjustment 1 - M2 trained with theta-loss only"),
    "a2": ("A2", "Adjustment 2 - M2 prediction refined by M1 (hybrid)"),
}
L2_ROWS = {  # method in the L2 run's files -> (id, label)
    "m2": ("A3", "Adjustment 3 - M2 trained with an L2 theta-loss"),
    "a1": ("A1+A3", "Adjustments 1 and 3 - theta-loss only, L2"),
}


def read_scores(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """method -> metric -> one value per case, in case order. Missing is NaN."""
    rows: dict[str, dict[int, dict[str, float]]] = {}
    with (folder / "per_image.csv").open() as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["method"], {})[int(r["image"])] = {k: float(r[k]) if r.get(k) else np.nan for k in METRICS}
    return {m: {k: np.array([cases[i][k] for i in sorted(cases)]) for k in METRICS} for m, cases in rows.items()}


def bootstrap_interval(diff: np.ndarray, resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean of ``diff``, resampling cases."""
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)])
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired(scores: np.ndarray, reference: np.ndarray) -> tuple[str, str]:
    """Mean difference with its interval, and the share of cases that improved.
    A row that is the reference to two decimals (a model that never edits) gets
    a plain 0.00: counting which side of zero its rounding noise falls on would
    mean nothing."""
    diff = scores - reference
    low, high = bootstrap_interval(diff)
    if max(abs(low), abs(high)) < 0.005:
        return "0.00", ""
    return f"{diff.mean():+.2f} [{low:+.2f}, {high:+.2f}]", f"{100 * (diff < 0).mean():.0f}%"


def combine(base: Path, l2: Path, out: Path, test: str) -> list[str]:
    first, second = read_scores(base), read_scores(l2)
    a, b = first["none"]["dE00"], second["none"]["dE00"]
    if len(a) != len(b) or np.abs(a - b).max() > 1e-4:
        raise SystemExit(f"{base} and {l2} did not score the same cases: their no-edit rows differ")

    table = [(*BASE_ROWS[m], first[m]) for m in BASE_ROWS if m in first]
    table += [(*L2_ROWS[m], second[m]) for m in L2_ROWS if m in second]
    out.mkdir(parents=True, exist_ok=True)

    def cell(values: np.ndarray, digits: int = 3) -> str:
        return "n/a" if np.isnan(values).all() else f"{np.nanmean(values):.{digits}f}"

    title = "T1 synthetic" if test == "t1" else "T2 FiveK expert"
    lines = [
        f"### {title} - {len(a)} test cases, first run and L2 models together",
        "",
        "| ID | Method | dE00 (lower) | PSNR (higher) | SSIM (higher) | LPIPS (lower) | theta-MAE (lower) "
        "| dE00 against no edit (95% interval) | Cases better than no edit | Time / img (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ident, label, scores in table:
        against, better = ("", "") if ident == "-" else paired(scores["dE00"], a)
        cells = [cell(scores[k]) for k in ("dE00", "PSNR", "SSIM", "LPIPS", "theta_MAE")]
        lines.append(f"| {ident} | {label} | " + " | ".join(cells) + f" | {against} | {better} | {cell(scores['seconds'], 4)} |")

    # The adjustments are changes to M2, so they are also judged against it.
    m2 = first.get("m2")
    adjustments = [(ident, scores) for ident, _, scores in table if ident.startswith("A")]
    if m2 is not None and adjustments:
        lines += [
            "",
            "Adjustments against M2, same cases:",
            "",
            "| ID | dE00 against M2 (95% interval) | Cases better than M2 |",
            "|---|---|---|",
        ]
        lines += [f"| {ident} | " + " | ".join(paired(scores["dE00"], m2["dE00"])) + " |" for ident, scores in adjustments]
    lines += ["", f"Joined from {base}/ and {l2}/ by scripts/combine_results.py. In the 'against' columns negative is better."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    with (out / "per_image.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "method", *METRICS])
        for i in range(len(a)):
            for ident, _, scores in table:
                values = ["" if np.isnan(scores[k][i]) else repr(float(scores[k][i])) for k in METRICS]
                writer.writerow([i, "none" if ident == "-" else ident.lower(), *values])

    for name in ("per_slider_mae.csv", "per_slider_corr.csv"):  # T1 only
        if (base / name).exists() and (l2 / name).exists():
            header, *rows = list(csv.reader((base / name).open()))
            rows = [[BASE_ROWS[r[0]][0].lower(), *r[1:]] for r in rows if r[0] in BASE_ROWS]
            rows += [[L2_ROWS[r[0]][0].lower(), *r[1:]] for r in csv.reader((l2 / name).open()) if r[0] in L2_ROWS]
            with (out / name).open("w", newline="") as f:
                csv.writer(f).writerows([header, *rows])
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=["t1", "t2"])
    parser.add_argument("--base", default=None, help="first run's results (default results/<test>)")
    parser.add_argument("--l2", default=None, help="L2 models' results (default results/l2/<test>)")
    parser.add_argument("--out", default=None, help="default results/main/<test>")
    args = parser.parse_args()
    out = Path(args.out or f"results/main/{args.test}")
    lines = combine(Path(args.base or f"results/{args.test}"), Path(args.l2 or f"results/l2/{args.test}"), out, args.test)
    print("\n".join(lines))
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
