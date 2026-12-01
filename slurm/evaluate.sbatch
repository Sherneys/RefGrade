#!/bin/bash
#SBATCH --job-name=refgrade-eval
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out

# Fills the results tables on the test split: T1 (synthetic, true sliders
# known) and T2 (Expert C). Rows whose checkpoint is missing are skipped.
#
#     sbatch slurm/evaluate.sbatch
#     TESTS=t1 sbatch slurm/evaluate.sbatch
#     TESTS=t1 EXTRA="--limit 20" sbatch slurm/evaluate.sbatch
#
# EXTRA is passed to scripts/evaluate.py as written.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for test in ${TESTS:-t1 t2}; do
    "$PY" -u scripts/evaluate.py "$test" --data "$DATA/raw_512" --expert "$DATA/expert_c_512" \
        --m2 "$RUNS/m2_full/best.pt" --a1 "$RUNS/a1_theta_only/best.pt" \
        --out "$JOB_SCRATCH/$test" --workers "$((SLURM_CPUS_PER_TASK - 2))" ${EXTRA:-}
    mkdir -p "results/$test"
    cp -r "$JOB_SCRATCH/$test/." "results/$test/"
    echo "$test done; tables copied to results/$test/"
done
