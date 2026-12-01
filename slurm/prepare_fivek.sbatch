#!/bin/bash
#SBATCH --job-name=refgrade-fivek
#SBATCH --partition=research
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out

# Fetches MIT-Adobe FiveK into lab scratch as 512 px copies: all 5,000 RAW
# photos, then Expert C's edits of the 500 test photos (all that the T2
# evaluation uses). No GPU needed.
#
#     LIMIT=20 sbatch slurm/prepare_fivek.sbatch     # a 20-photo trial first
#     sbatch slurm/prepare_fivek.sbatch              # the full set
#
# RAW photos arrive test split first, then val, then train, so a download that
# is still unfinished is already usable. The RAW step ends by printing its
# download rate and how long the rest would take at that rate.
#
# Photos already converted are skipped, so if the job stops at its time limit,
# or the log ends with some photos "failed", submit the same line again.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

limit=${LIMIT:+--limit $LIMIT}

# No indexing step: the archive's table of contents and the train/val/test
# split ship with the project (scripts/fivek_index.json, fivek_splits.json)
# and are copied into $DATA on first use.
"$PY" -u scripts/prepare_fivek.py raw --out "$DATA" --workers "$SLURM_CPUS_PER_TASK" $limit
"$PY" -u scripts/prepare_fivek.py expert --out "$DATA" --workers "$SLURM_CPUS_PER_TASK" $limit

echo "cached so far: $(find "$DATA/raw_512" -name '*.npy' | wc -l) RAW, $(find "$DATA/expert_c_512" -name '*.png' | wc -l) expert, $(du -sh "$DATA" | cut -f1) in $DATA"
