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
#     M2_RUN=m2_l2 A1_RUN=a1_l2 RESULTS=results/l2 sbatch slurm/evaluate.sbatch
#
# M2_RUN and A1_RUN name the training runs to score (default m2_full and
# a1_theta_only). RESULTS is the folder the tables are copied to (default
# results); give another run its own folder so it does not overwrite these.
# EXTRA is passed to scripts/evaluate.py as written.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

M2_RUN="${M2_RUN:-m2_full}"
A1_RUN="${A1_RUN:-a1_theta_only}"
RESULTS="${RESULTS:-results}"
echo "scoring M2 from $M2_RUN and A1 from $A1_RUN; tables go to $RESULTS/"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for test in ${TESTS:-t1 t2}; do
    "$PY" -u scripts/evaluate.py "$test" --data "$DATA/raw_512" --expert "$DATA/expert_c_512" \
        --m2 "$RUNS/$M2_RUN/best.pt" --a1 "$RUNS/$A1_RUN/best.pt" \
        --out "$JOB_SCRATCH/$test" --workers "$((SLURM_CPUS_PER_TASK - 2))" ${EXTRA:-}
    mkdir -p "$RESULTS/$test"
    cp -r "$JOB_SCRATCH/$test/." "$RESULTS/$test/"
    echo "$test done; tables copied to $RESULTS/$test/"
done
