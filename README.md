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
| A3 | M2 trained with an L2 θ-loss (added after the first results) | θ + image + preset |

Project brief: [RefGrade_Project.pdf](RefGrade_Project.pdf)
(2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems).

## Status

| Part | State |
|---|---|
| Edit pipeline E(I; θ), 26 sliders | done, tested |
| B0 Reinhard, M1 optimiser | done, tested |
| M2 network, training script, A1 / A2 | trained on the cluster on 1 Dec 2026, and again with an L2 θ-loss on 2 Dec (kept as a third adjustment, A3); **good on the synthetic test, no gain on Expert C**, see [First training run](#first-training-run-1-dec-2026), [Test results](#test-results-1-dec-2026) and [L2 θ-loss](#l2-θ-loss-2-dec-2026) |
| Preprocessing P1 (Gaussian pyramid, Lab) and P2 (sensor noise, bilateral filter) | done, tested |
| Metrics (ΔE00, PSNR, SSIM, LPIPS, θ-MAE), evaluation script, heatmap | done; T1 and T2 run on the full test split on the cluster, LPIPS included |
| Lightroom `.xmp` export, CLI, live demo | done; the preset has not been opened in Lightroom yet |
| MIT-Adobe FiveK | downloaded to the department cluster on 1 Dec 2026: all 5,000 RAW photos and Expert C's 500 test edits as 512 px copies (5.1 GB). This repository's own `data/` folder holds only a 20-photo pilot |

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
download ([slurm/](slurm/README.md)): on 1 Dec 2026 the whole download took
1 hour 17 minutes there, with the RAW photos arriving at 13 MB/s. The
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
per-slider θ-MAE heatmap and `per_slider_corr.csv`, the correlation between
each predicted slider and the true one. A "no edit" row is included as a
floor: a method that scores worse than it is doing harm.

The θ term of the loss is L1 by default, as in the brief. `--theta-loss l2`
(or `huber`) on `train_m2.py` changes it; `--m2` and `--a1` on `evaluate.py`
choose which checkpoints fill the M2 and A1 rows.

The main table keeps M2, A1 and A2 as the brief defines them and adds the L2
models as a third adjustment: A3 is M2 with the L2 θ-loss, A1+A3 is the θ-loss
alone in its L2 form. They are scored by a second evaluation into `results/l2/`,
and one command joins both runs into `results/main/` without running any model:

```bash
uv run python scripts/combine_results.py t1
```

```bash
uv run python scripts/combine_results.py t2
```

Its `summary.md` is the table for the slides: every row, each with its ΔE00
difference from no edit and a 95% bootstrap interval, and the adjustments set
against M2 as well. It stops if the two runs did not score the same cases.

Training cost on an M1 Pro (measured, model compute only): about 0.86 s per
batch of 32 with the full loss, so about 36 minutes per epoch of 80,000 triplets
and about 18 hours for all 30 epochs. On the department's B200 a timing run on
1 Dec 2026 took 7 seconds for an epoch of 4,000 triplets, data loading and
validation included, which scales to about 70 minutes for all 30 epochs.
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
scripts/         prepare_fivek.py, train_m2.py, evaluate.py, combine_results.py
slurm/           job scripts for the department's DGX B200
app/demo.py      live demo
tests/           49 tests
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
the reference carried Expert C's consistent style. That last reading did not
survive the full test: on 500 pairs both score worse than no edit
([Test results](#test-results-1-dec-2026)).

Two things follow. T1 pairs random photos, so B0 and M1 may land below the
"no edit" row there, which is the content-mismatch limitation from slide 11
showing up in the main table, not only in a failure case. And the recovered
slider values are not unique (several θ give the same image), so θ-MAE stays high
even when the image matches; ΔE00 is the fairer headline number.

## First training run (1 Dec 2026)

M2 and A1 trained on the cluster on all 80,000 triplets. Both stopped early at
epoch 12, after about 20 minutes each. On the 2,000 validation triplets:

| | ΔE00 | θ-MAE |
|---|---|---|
| No edit (θ = 0) | 8.77 | 0.250 |
| M2, full loss (best epoch, 7) | 6.53 | 0.250 |
| A1, θ-loss only | 8.77 | 0.250 |

A1 collapsed: it answers θ ≈ 0 for every input (mean absolute output 0.0001 of
a slider's range), so its row is the no-edit row; measured directly on the
first 1,000 triplets, the two agree to three decimals. Half of all sampled slider values are exactly zero,
and the answer that minimises an L1 loss is the median, which stays at zero
unless the network is sure a slider moved.

M2's image terms pull it off that answer. Its render is about a quarter closer
to the target than no edit, but its slider values are no closer to the true
ones than zero is, measured by θ-MAE. By group, only white balance is slightly
better (0.243 against 0.256) and exposure is slightly worse (0.263 against
0.254). So by θ-MAE the network improves the picture without recovering the
sliders.

A second look, on 400 triplets from the four held-out photos of the local
pilot, shows where M2's gain comes from. Its exposure, white-balance and
saturation outputs follow the true values (correlation 0.6 to 0.7), tone only
weakly (0.35), and its 16 HSL outputs stay at zero (mean size 0.003,
correlation about 0.06). HSL is 16 of the 26 sliders, which is most of why
θ-MAE does not move. Four photos is a small sample; the cluster's validation
set should confirm it.

These are validation numbers from one run; the test tables follow. The loss
was changed the next day, see [L2 θ-loss](#l2-θ-loss-2-dec-2026), and the
2,000 test cases there confirm the second look.

## Test results (1 Dec 2026)

`scripts/evaluate.py` on the 500 test photos, run on the cluster's B200 with the
two models from the first training run. The full tables (PSNR, SSIM, time per
image), per-image scores and the per-slider heatmap are in `results/t1/` and
`results/t2/`. "Against no edit" is the mean ΔE00 difference on the same cases,
with a 95% bootstrap interval; negative is better. `scripts/combine_results.py`
reproduces these columns, and `results/main/` holds the same rows together with
the L2 models added the next day.

**T1, synthetic**: 2,000 cases; the reference is another test photo carrying the
same θ.

| Method | ΔE00 | LPIPS | θ-MAE | Against no edit | Cases better than no edit |
|---|---|---|---|---|---|
| No edit | 8.44 | 0.106 | | | |
| B0 Reinhard | 15.07 | 0.212 | | +6.63 [+6.24, +7.00] | 22% |
| M1 optimisation | 14.28 | 0.213 | 0.373 | +5.84 [+5.49, +6.17] | 23% |
| **M2, full loss** | **6.43** | **0.066** | 0.250 | −2.01 [−2.23, −1.79] | 69% |
| A1, θ-loss only | 8.44 | 0.106 | 0.250 | 0.00 | |
| A2, M2 refined by M1 | 14.00 | 0.199 | 0.358 | +5.56 [+5.20, +5.89] | 24% |

**T2, Expert C**: 500 pairs; the reference is C's edit of another test photo, the
target is C's edit of this one.

| Method | ΔE00 | LPIPS | Against no edit | Pairs better than no edit |
|---|---|---|---|---|
| **No edit** | **13.12** | **0.165** | | |
| B0 Reinhard | 18.28 | 0.270 | +5.16 [+4.42, +5.91] | 25% |
| M1 optimisation | 18.01 | 0.283 | +4.90 [+4.19, +5.60] | 24% |
| M2, full loss | 13.70 | 0.167 | +0.58 [+0.24, +0.91] | 41% |
| A1, θ-loss only | 13.12 | 0.165 | 0.00 | |
| A2, M2 refined by M1 | 17.77 | 0.270 | +4.65 [+3.95, +5.35] | 26% |

What the tables say:

- On T1, M2 is the only method that beats no edit: ΔE00 is 24% lower and it wins
  on 69% of cases.
- On T2, nothing beats no edit. M2 is slightly but reliably worse. It helps
  where the photo starts far from the expert's version (farthest third: 20.3 to
  20.0) and hurts where it starts close (closest third: 7.2 to 8.8).
- B0, M1 and A2 are worse than no edit on both tests, by 5 to 7 ΔE00. A2 takes
  M2's answer and lets M1 refine it, which throws M2's gain away.
- A1 is the no-edit row, as on validation.
- No method has a θ-MAE below 0.250, the score of answering zero. M1 and A2 are
  well above it.

Limits: one training run, one seed. Not yet checked: how close the 26-slider
pipeline can get to Expert C at all. Fitting θ to the target itself would give
that ceiling and show how much of T2's 13.1 is out of any estimator's reach.

## L2 θ-loss (2 Dec 2026)

A1's collapse comes from the L1 θ-loss, so both models were trained again with
the squared error instead (`--theta-loss l2`, nothing else changed) and put
through the same two tests. The checkpoints are `runs/m2_l2` and `runs/a1_l2`,
the tables are in `results/l2/`. Both stopped early, at epochs 9 and 11, after
about 16 minutes each.

Decided on 2 Dec: the main table keeps M2, A1 and A2 as the brief defines them,
with the L1 loss, and the L2 models are reported as a third adjustment. **A3**
is M2 with the L2 θ-loss; **A1+A3** is the θ-loss alone, in its L2 form. The
demo and the CLI keep using the L1 M2 (`runs/m2_full`). The tables below are
cut from `results/main/`.

**T1, synthetic**, same 2,000 cases. "Against M2" is the mean ΔE00
difference on the same cases with a 95% bootstrap interval; negative is better.

| Model | ΔE00 | LPIPS | θ-MAE | Against no edit | Against M2 | Cases better than no edit |
|---|---|---|---|---|---|---|
| No edit | 8.44 | 0.106 | | | | |
| M2: full loss, L1 | 6.43 | 0.066 | 0.250 | −2.01 [−2.23, −1.79] | | 69% |
| A1: θ-loss only, L1 | 8.44 | 0.106 | 0.250 | 0.00 | +2.01 [+1.79, +2.23] | |
| A3: full loss, L2 | 6.32 | 0.064 | 0.269 | −2.12 [−2.33, −1.92] | −0.11 [−0.19, −0.03] | 69% |
| **A1+A3: θ-loss only, L2** | **6.20** | **0.062** | 0.267 | −2.24 [−2.43, −2.05] | −0.23 [−0.33, −0.13] | 71% |

**T2, Expert C**, same 500 pairs. Positive is worse.

| Model | ΔE00 | LPIPS | Against no edit | Against M2 | Pairs better than no edit |
|---|---|---|---|---|---|
| **No edit** | **13.12** | **0.165** | | | |
| M2: full loss, L1 | 13.70 | 0.167 | +0.58 [+0.24, +0.91] | | 41% |
| A3: full loss, L2 | 14.27 | 0.172 | +1.15 [+0.88, +1.41] | +0.57 [+0.39, +0.75] | 34% |
| A1+A3: θ-loss only, L2 | 14.00 | 0.168 | +0.88 [+0.62, +1.15] | +0.31 [+0.10, +0.53] | 36% |

**Slider recovery on T1**: mean correlation between predicted and true slider,
by group (`per_slider_corr.csv`). 1 is perfect, 0 is no relation.

| Sliders | M1 | M2 | A3 | A1+A3 |
|---|---|---|---|---|
| Exposure | 0.34 | 0.61 | 0.62 | 0.62 |
| White balance (2) | 0.37 | 0.58 | 0.59 | 0.63 |
| Tone (5) | 0.16 | 0.33 | 0.37 | 0.40 |
| Saturation, vibrance | 0.37 | 0.57 | 0.58 | 0.59 |
| HSL hue (8) | 0.05 | 0.06 | 0.15 | 0.23 |
| HSL saturation (8) | 0.03 | 0.03 | 0.14 | 0.21 |
| All 26 | 0.13 | 0.20 | 0.27 | 0.33 |

What this adds:

- **L2 cures the collapse.** A1 goes from the no-edit row to the best T1 score
  of any model here. With L2 the image and histogram terms no longer help:
  θ-loss alone is slightly better than the full loss on T1 (−0.12 [−0.20,
  −0.04]). With L1 they were the only thing keeping M2 off zero.
- **M2 was recovering sliders all along, the global ones.** Exposure, white
  balance and saturation correlate at about 0.6 with the truth under either
  loss. θ-MAE hid this: it stays at or above 0.250, the score of answering
  zero, and gets worse under L2 (0.27), because a mean absolute error rewards
  the median answer, which is zero for a slider that is untouched half the time.
- **HSL is the weak part.** L2 lifts the 16 HSL sliders from no relation to a
  weak one (0.03 to 0.06 becomes 0.14 to 0.23). Within tone, blacks and
  contrast are read well (0.50 to 0.74), highlights and whites poorly (under 0.2),
  and the purple and magenta bands not at all.
- **On Expert C the change makes things worse.** Both L2 models are further
  from the expert's edit than the L1 model, which was already behind no edit.
  On the third of pairs that start farthest from the expert's version, the L1
  model gained a little (20.3 to 20.0) and the L2 models lose (21.4 and 21.0).
  A model that commits to larger edits pays for it when the edit is wrong, so
  the gap on T2 is not a matter of this loss.
- **A2 does not depend on where it starts.** Refining the L2 model's answer
  with M1 gives 14.0 on T1 and 17.8 on T2, the same as from the L1 model. M1's
  objective pulls every starting point to the same poor answer.

Limits: still one seed per model. Validation ΔE00 moves by about 0.1 from one
epoch to the next, as much as the T1 gap between the L1 and L2 models, so the
intervals above compare these four checkpoints, not the two recipes. The cure
of A1's collapse (8.44 to 6.20) is far outside that noise. The T2 ceiling
(fitting θ to the target itself) is still not measured.
