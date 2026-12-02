# Running RefGrade on the CP DGX B200

The department's GPU machine is a shared SLURM cluster. You log in to a small
front machine, hand it a job script with `sbatch`, and the script runs on the
GPU machine when a slot is free. The job scripts here follow the cluster's own
[documentation](https://gitlab.nattee.net/cp-dgx/docs/-/tree/main/slurm); its
README has a one-page summary of the rules.

Status (1 Dec 2026): all eight steps have run on the cluster. The environment
built in 33 seconds, the GPU check saw the B200 and passed the test suite, and
the full download took 1 hour 17 minutes: all 5,000 RAW photos and Expert C's
500 test edits, 5.1 GB as 512 px copies. The timing run took 7 seconds for its
epoch, and M2 and A1 then trained in 23 and 18 minutes, both stopping early at
epoch 12 (about 113 and 90 seconds per epoch). The evaluation took 35 minutes
(T1 about 9, T2 about 26). On 2 Dec both models were trained again with an L2
θ-loss (16 minutes each) and scored in 11 minutes, see
[A second experiment](#a-second-experiment). Resuming after a cut-off has not
happened on the cluster; it was only dry-run on a Mac against a stand-in for
its folders.

## What the cluster allows

- **One GPU for up to 6 hours** per job by default. Two GPUs or 12 hours need
  `--qos=medium`. Four GPUs need `--qos=low`, which can be interrupted.
- **Two running jobs per lab**, shared with your lab-mates. Jobs without a GPU
  count too. A third job waits, and `squeue` shows the reason `AssocGrpJobsLimit`.
- **Nothing is backed up**, and scratch files unused for 60 days are removed.
  Bring results back to your own machine.

## Once: get the project onto the cluster

Connect to the Chula VPN first. From the project folder on your own machine,
with your cluster user name in place of `<you>`:

```bash
rsync -av --exclude .venv --exclude data --exclude outputs --exclude runs --exclude results --exclude __pycache__ ./ <you>@161.200.93.55:RefGrade/
```

Then log in. Every command below is run from the project folder on the cluster.

```bash
ssh <you>@161.200.93.55
```

```bash
cd ~/RefGrade
```

## The jobs, in order

| Step | Command | GPU | Time limit |
|---|---|---|---|
| 1. Build the Python environment | `sbatch slurm/setup_venv.sbatch` | none | 40 min |
| 2. Check the GPU and run the tests | `sbatch slurm/check_gpu.sbatch` | 1 | 10 min |
| 3. Trial download, 20 photos | `LIMIT=20 sbatch slurm/prepare_fivek.sbatch` | none | 6 h |
| 4. Full FiveK download | `sbatch slurm/prepare_fivek.sbatch` | none | 6 h |
| 5. Timing run, one short epoch | `RUN=timing EXTRA="--epochs 1 --limit 200" sbatch slurm/train.sbatch` | 1 | 6 h |
| 6. Train M2 | `RUN=m2_full sbatch slurm/train.sbatch` | 1 | 6 h |
| 7. Train the A1 ablation | `RUN=a1_theta_only LOSS=theta_only sbatch slurm/train.sbatch` | 1 | 6 h |
| 8. Results tables T1 and T2 | `sbatch slurm/evaluate.sbatch` | 1 | 3 h |

Wait for each of steps 1 to 5 to finish before the next. Steps 6 and 7 can run
at the same time if nobody else in your lab has a job running.

**Step 3 tells you how long the download will take.** Its log ends with the
measured download rate and an estimate for the remaining photos. From a home
connection the MIT server gave about 1 MB/s, which would mean about 14 hours
for the 49 GB of RAW photos. On the cluster the trial measured about 10 MB/s,
and the full download on 1 Dec 2026 then finished in one job: 62 minutes for
the RAW photos at 13 MB/s and 15 minutes for the Expert C edits.

The download needs no indexing step: the archive's table of contents and the
train/val/test split come with the project. RAW photos arrive test split
first, then val, then train, and the log ends with a count per split, such as
`RAW photos cached: test 500/500, val 500/500, train 1830/4000`. Expert C's
edits are fetched for the 500 test photos only (16 GB), which is all T2 uses.

The time limits are ceilings, not estimates; each step has been timed
once on this machine. A shorter honest limit starts sooner, and any limit can be
overridden when submitting, for example `sbatch --time=01:00:00 slurm/train.sbatch`.

**Step 5 tells you whether training fits in one job.** It trains on 200 photos
(4,000 triplets). Look at the `seconds` column of `runs/timing/log.csv`: the
full 30-epoch schedule takes about 600 times that. Under 36 seconds means the
whole schedule fits in 6 hours. The first epoch includes start-up time, so this
estimate runs high. Measured on 1 Dec 2026: 7 seconds, so about 70 minutes
for the full schedule.

## A second experiment

The same two scripts run a variant; only the names change. `EXTRA` is passed to
the Python script as written, `M2_RUN` and `A1_RUN` say which training runs to
score, and `RESULTS` is the folder the tables are copied to, so the first
tables are not overwritten. The L2 θ-loss runs of 2 Dec 2026 were:

```bash
RUN=m2_l2 EXTRA="--theta-loss l2" sbatch slurm/train.sbatch
```

```bash
RUN=a1_l2 LOSS=theta_only EXTRA="--theta-loss l2" sbatch slurm/train.sbatch
```

```bash
M2_RUN=m2_l2 A1_RUN=a1_l2 RESULTS=results/l2 EXTRA="--methods none m2 a1 a2" sbatch slurm/evaluate.sbatch
```

`--methods` leaves out B0 and M1, which do not depend on the trained model.
M1 is what makes T2 slow, so this evaluation took 11 minutes instead of 35.

In the main table these two models are the third adjustment, A3 and A1+A3.
Once `results/` and `results/l2/` are copied back to your own machine,
`scripts/combine_results.py` joins them into `results/main/`; it runs no model,
so it needs no job (see the main README).

## If a training job is cut off

A job that reaches its time limit is killed without warning. Training saves its
state after every epoch, so submit the same line again and it carries on from
the last finished epoch:

```bash
RUN=m2_full sbatch slurm/train.sbatch
```

`RUN` names the experiment. A new experiment needs a new `RUN`, otherwise it
would resume the old one, and two jobs must never use the same `RUN` at once.

`slurm/prepare_fivek.sbatch` is safe to resubmit in the same way: photos
already converted are skipped. Its log ends with a count of photos that
failed; resubmit to retry those.

## Watching jobs

A live view of the queue and of each running job's latest log lines, from your
own machine:

```bash
ssh -t <you>@161.200.93.55 RefGrade/slurm/watch.sh
```

Or by hand, on the cluster:

```bash
squeue -u $USER -o '%.18i %.12q %.14b %.10l %.10T %r'
```

```bash
tail -f slurm/logs/refgrade-train-<jobid>.out
```

The cluster never sends email. A job that is refused when you submit it names
the limit it broke and creates nothing.

## Where things end up

| What | Where |
|---|---|
| Python environment | `/scratch/<lab>/<you>/venvs/refgrade` |
| FiveK, 512 px copies | `/scratch/<lab>/<you>/refgrade/fivek` |
| Checkpoints while training | `/scratch/<lab>/<you>/refgrade/runs/<RUN>` |
| Kept from each run: `best.pt`, `log.csv`, `config.json` | `runs/<RUN>/` in the project folder |
| Results tables and heatmap | `results/t1/`, `results/t2/` in the project folder |
| Job logs | `slurm/logs/` |

Checkpoints sit in your own scratch folder, not in the per-job folder the
cluster creates, so that a later job can find them and resume.

Bring the results back, from your own machine:

```bash
rsync -av <you>@161.200.93.55:RefGrade/runs <you>@161.200.93.55:RefGrade/results ./
```

## Files

```
common.sh             paths, caches and thread count; sourced by every job
setup_venv.sbatch     uv sync into lab scratch, from uv.lock
check_gpu.sbatch      PyTorch sees the B200; the test suite passes there
prepare_fivek.sbatch  scripts/prepare_fivek.py: raw, then expert
train.sbatch          scripts/train_m2.py with --resume true
evaluate.sbatch       scripts/evaluate.py t1 and t2
watch.sh              live view of your jobs and their logs; run it over ssh -t
logs/                 job output
```
