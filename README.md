# RefGrade

Recover interpretable photo-editing parameters from a reference image.

Give RefGrade your photo **I** and a reference **R** of any scene whose look you
like. It returns 26 human-readable slider values **θ** (exposure, white balance,
tone, HSL), the edited photo **E(I; θ)** rendered by its own pipeline, and a
Lightroom `.xmp` preset. Three estimators share one differentiable edit pipeline:

| ID | Estimator | Output |
|---|---|---|
| B0 | Reinhard colour transfer (classical baseline) | image only |
| M1 | Classical optimisation of θ (Adam on a Lab histogram loss) | θ + image + preset |
| M2 | ResNet-18 regressor (deep learning) | θ + image + preset |
| A1 | M2 trained with the θ-loss only (ablation) | θ + image + preset |
| A2 | M2 prediction refined by M1 (hybrid) | θ + image + preset |

Project brief: [RefGrade_Project.pdf](RefGrade_Project.pdf)
(2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems).

## Status

| Part | State |
|---|---|
| Edit pipeline E(I; θ), 26 sliders | done, tested |
| B0 Reinhard, M1 optimiser | done, tested |
| M2 network, training script, A1 / A2 | code done and smoke-tested; **not trained yet** |
| Preprocessing P1 (Gaussian pyramid, Lab) and P2 (sensor noise, bilateral filter) | done, tested |
| Metrics (ΔE00, PSNR, SSIM, LPIPS, θ-MAE), evaluation script, heatmap | done; T1 and T2 run end to end on a 20-photo FiveK pilot. LPIPS not exercised yet |
| Lightroom `.xmp` export, CLI, live demo | done; the preset has not been opened in Lightroom yet |
| MIT-Adobe FiveK | archive indexed, splits fixed, 20 RAW photos + 4 Expert C edits converted and checked; **full download pending** |

## Setup

Needs [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync --all-extras
```

```bash
uv run pytest
```

## Try it

Grade one photo from a reference (JPEG, PNG, TIFF or RAW):

```bash
uv run refgrade my_photo.jpg reference.jpg --method m1 --out outputs/first
```

This writes `edited.jpg`, `sliders.json` and `preset.xmp`. `--method` is one of
`b0`, `m1`, `m2`, `a2`; the last two need trained weights. `--l1` sets M1's
sparsity weight (higher gives fewer, gentler sliders).

Live demo (upload photo + reference, get sliders, edited photo and preset):

```bash
uv run python app/demo.py
```

## The edit pipeline

`refgrade/pipeline.py`. Input is scene-linear RGB, output is display sRGB. No
learned weights; every stage is differentiable, so an image loss sends gradients
back to θ. That one property is what lets M1 optimise θ directly and lets M2
train on the rendered image instead of on slider values alone.

1. **White balance** - temperature / tint as per-channel gains in linear RGB
2. **Exposure** - multiply by 2^EV
3. **Gamma** - linear to sRGB display encoding
4. **Tone** - contrast S-curve; highlights, shadows, whites, blacks through smooth luminance masks
5. **HSL** - 8 hue bands with Gaussian (von Mises) weights; hue shift and saturation per band
6. **Saturation / vibrance** - global chroma scale; vibrance protects already-vivid pixels

Tone runs after gamma, which swaps steps 3 and 4 of slide 7 in the brief. Tone
sliders are perceptual: the S-curve pivots on perceptual mid-grey and lifting
the blacks needs an additive offset at encoded black. The tone curve is built
from three monotone steps, so no slider combination can invert tones.

| Group | Sliders | Range | Lightroom value |
|---|---|---|---|
| Light | Exposure | ±1.5 EV | same, in EV |
| White balance | Temperature, Tint | ±1 | ×100 |
| Tone | Contrast, Highlights, Shadows, Whites, Blacks | ±1 | ×100 |
| Colour | Saturation, Vibrance | ±1 | ×100 |
| HSL | Hue ×8, Saturation ×8 (red, orange, yellow, green, aqua, blue, purple, magenta) | ±0.5 / ±1 | ×200 / ×100 |

About the preset: the numbers are the ones RefGrade's own renderer used.
Lightroom's sliders follow Adobe's private maths, so the same numbers give a
similar, not identical, result there. White balance is written as incremental
temperature/tint, which Lightroom applies to JPEG/TIFF; a RAW file wants an
absolute Kelvin value that cannot be known from a reference image.

## Data: MIT-Adobe FiveK

5,000 RAW photos, each retouched by five experts. The archive is one 50.8 GB tar;
`scripts/prepare_fivek.py` never stores it. It reads the tar's table of contents
with HTTP range requests, fetches one DNG at a time, demosaics to linear RGB,
shrinks to 512 px with a Gaussian pyramid (P1) and keeps only that copy (about
1 MB per photo, 5 GB in total). It can be stopped and resumed.

The archive's table of contents and the 4,000 / 500 / 500 split by photo ship
with the project (`scripts/fivek_index.json`, `scripts/fivek_splits.json`) and
are copied into the dataset folder on first use, so every machine and every team
member works on the same photos. What remains is the download itself:

```bash
uv run python scripts/prepare_fivek.py raw
```

```bash
uv run python scripts/prepare_fivek.py expert
```

`raw` converts every photo not yet cached, test split first, then val, then
train, so an unfinished download is already usable; it ends with its download
rate and a count per split. `expert` fetches Expert C's edits for the 500 test
photos, which is all T2 needs (about 32 MB each, 16 GB of transfer), and keeps
512 px sRGB copies. Add `--limit N` or `--names ...` for a part, and `--dry-run`
to see what a command would fetch.

The MIT server is slow and drops connections. Measured from a home connection on
1 Dec 2026: 0.2 to 0.6 MB/s on one connection and about 1 MB/s in total on
eight, the default; sixteen was no better. At 1 MB/s the RAW set takes about
14 hours and the Expert C test edits about 4.5. Both steps retry and resume. A
Hugging Face mirror was no faster from the same connection, and its schema lists
image columns, not RAW files. The department cluster is the better place to run the
download ([slurm/](slurm/README.md)); its speed has not been measured yet. The
dataset ships with its own licence files; read them before using it.

Every script also accepts a plain folder of images in place of the FiveK cache,
which is how the smoke tests run.

## Experiments

Train M2 (30 epochs, AdamW, cosine decay, early stopping on validation ΔE00) and
the A1 ablation:

```bash
uv run python scripts/train_m2.py --data data/fivek/raw_512 --out runs/m2_full
```

```bash
uv run python scripts/train_m2.py --data data/fivek/raw_512 --out runs/a1_theta_only --loss theta_only
```

Fill the results table. T1 is the synthetic test (true θ known); T2 uses Expert C
(reference = C's edit of photo B, ground truth = C's edit of photo A):

```bash
uv run python scripts/evaluate.py t1 --data data/fivek/raw_512
```

```bash
uv run python scripts/evaluate.py t2 --data data/fivek/raw_512 --expert data/fivek/expert_c_512
```

Each run writes `summary.md` (the table), `per_image.csv`, and for T1 the
per-slider θ-MAE heatmap. A "no edit" row is included as a floor: a method that
scores worse than it is doing harm.

Training cost on an M1 Pro (measured, model compute only): about 0.86 s per
batch of 32 with the full loss, so about 36 minutes per epoch of 80,000 triplets
and about 18 hours for all 30 epochs. A CUDA GPU will be several times faster.
The first run downloads the ImageNet ResNet-18 weights (about 45 MB).

On the department's DGX B200, a SLURM cluster, use the job scripts in
[slurm/](slurm/README.md). Add `--resume true` to `train_m2.py` and it carries
on from `last.pt` in its output folder, which is how a job cut off by a time
limit continues.

## Layout

```
refgrade/
  sliders.py     the 26 sliders: names, ranges, sampling, Lightroom units
  color.py       sRGB / linear / Lab conversions, CIEDE2000
  pipeline.py    E(I; θ), the differentiable edit pipeline
  preprocess.py  P1 Gaussian pyramid; P2 sensor noise + bilateral filter
  losses.py      soft histograms, look distance, sparsity
  reinhard.py    B0
  optimize.py    M1
  model.py       M2
  api.py         one entry point for every method
  data.py        photo store, splits, synthetic triplets, expert pairs
  metrics.py     ΔE00, PSNR, SSIM, LPIPS, θ-MAE
  xmp.py         Lightroom preset export
  io.py, cli.py
scripts/         prepare_fivek.py, train_m2.py, evaluate.py
slurm/           job scripts for the department's DGX B200
app/demo.py      live demo
tests/           46 tests
```

## Early finding to plan around

On four very different sample photos (not FiveK), with the reference taken from
another scene, both classical methods scored **worse than not editing at all**:
ΔE00 11.5 for no edit, 25.2 for B0, and 20.4 down to 15.3 for M1 as its sparsity
weight rises from 0.002 to 0.1. They match the reference's statistics, and those
mix the look with the scene's content. When source and reference are the same
scene, M1 recovers the look well (ΔE00 from 10.8 down to about 0.8).

The 20-photo FiveK pilot points the same way, on far too few cases to be a
result: on T1 (8 cases) no edit scored 7.5, B0 22.7 and M1 20.4; on T2 (2 pairs)
no edit scored 13.3, B0 10.3 and M1 11.9, so the classical methods did help when
the reference carried Expert C's consistent style.

Two things follow. T1 pairs random photos, so B0 and M1 may land below the
"no edit" row there, which is the content-mismatch limitation from slide 11
showing up in the main table, not only in a failure case. And the recovered
slider values are not unique (several θ give the same image), so θ-MAE stays high
even when the image matches; ΔE00 is the fairer headline number.
