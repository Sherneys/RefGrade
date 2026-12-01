# Running RefGrade on the CP DGX B200

The department's GPU machine is a shared SLURM cluster. You log in to a small
front machine, hand it a job script with `sbatch`, and the script runs on the
GPU machine when a slot is free. The job scripts here follow the cluster's own
[documentation](https://gitlab.nattee.net/cp-dgx/docs/-/tree/main/slurm); its
README has a one-page summary of the rules.

Status: the scripts were dry-run on a Mac against a stand-in for the cluster's
folders (train, resume after a cut-off, evaluate). They have not run on the
cluster itself yet.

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
for the 49 GB of RAW photos and several resubmissions of step 4; the cluster's
own connection has not been measured yet.

The download needs no indexing step: the archive's table of contents and the
train/val/test split come with the project. RAW photos arrive test split
first, then val, then train, and the log ends with a count per split, such as
`RAW photos cached: test 500/500, val 500/500, train 1830/4000`. Expert C's
edits are fetched for the 500 test photos only (16 GB), which is all T2 uses.

The time limits are ceilings, not estimates; nothing has been timed on this
machine yet. A shorter honest limit starts sooner, and any limit can be
overridden when submitting, for example `sbatch --time=01:00:00 slurm/train.sbatch`.

**Step 5 tells you whether training fits in one job.** It trains on 200 photos
(4,000 triplets). Look at the `seconds` column of `runs/timing/log.csv`: the
full 30-epoch schedule takes about 600 times that. Under 36 seconds means the
whole schedule fits in 6 hours. The first epoch includes start-up time, so this
estimate runs high.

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
logs/                 job output
```
