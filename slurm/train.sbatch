#!/bin/bash
#SBATCH --job-name=refgrade-train
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out

# Trains M2, or the A1 ablation, on one GPU. This is the default tier `high`:
# one GPU for at most 6 hours, never interrupted.
#
#     RUN=m2_full sbatch slurm/train.sbatch
#     RUN=a1_theta_only LOSS=theta_only sbatch slurm/train.sbatch
#     RUN=timing EXTRA="--epochs 1 --limit 200" sbatch slurm/train.sbatch
#
# EXTRA is passed to scripts/train_m2.py as written.
#
# A job that reaches its time limit is killed without warning. Submit the same
# line again and it carries on from the last finished epoch. RUN names the
# experiment, so a new experiment needs a new RUN, and two jobs must never
# share one.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

RUN="${RUN:-m2_full}"
LOSS="${LOSS:-full}"
OUT="$RUNS/$RUN"
echo "run $RUN, loss $LOSS, checkpoints in $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Two CPUs stay free for the training process itself; the rest load photos.
"$PY" -u scripts/train_m2.py --data "$DATA/raw_512" --out "$OUT" --loss "$LOSS" \
    --workers "$((SLURM_CPUS_PER_TASK - 2))" --resume true ${EXTRA:-}

# Scratch is temporary; the files worth keeping go back to the project folder.
mkdir -p "runs/$RUN"
cp "$OUT/best.pt" "$OUT/log.csv" "$OUT/config.json" "runs/$RUN/"
echo "finished $(date "+%F %T"); best.pt, log.csv and config.json copied to runs/$RUN/"
