# Shared setup for every RefGrade job on the CP DGX B200. Sourced by the
# .sbatch files in this folder, never run on its own.
#
# The paths and cache locations follow the cluster's rules:
# https://gitlab.nattee.net/cp-dgx/docs/-/tree/main/slurm

: "${SLURM_JOB_ID:?submit this with sbatch from the project folder; it does not run directly}"

LAB="$SLURM_JOB_ACCOUNT"                    # your lab group, lab_<professor>
USER_SCRATCH="/scratch/$LAB/$USER"          # kept between jobs (swept after 60 days untouched)
JOB_SCRATCH="/scratch/$LAB/jobs/$SLURM_JOB_ID"   # made by SLURM for this job only

VENV="$USER_SCRATCH/venvs/refgrade"
PY="$VENV/bin/python"
WORK="$USER_SCRATCH/refgrade"               # everything RefGrade keeps between jobs
DATA="$WORK/fivek"                          # the 512 px FiveK copies
RUNS="$WORK/runs"                           # checkpoints, so a later job can resume

# Without this, numeric libraries start one thread per core of the whole machine.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

# Temp files and caches go to scratch. Their defaults are the machine's shared
# /tmp and your home, which is a slow network disk when seen from a job.
export TMPDIR="$JOB_SCRATCH"
export CUDA_CACHE_PATH="$USER_SCRATCH/.nv"
export UV_CACHE_DIR="$USER_SCRATCH/.uv-cache"
export TORCH_HOME="$USER_SCRATCH/.torch"    # ResNet-18 and LPIPS weights
export HF_HOME="$USER_SCRATCH/.hf"
export MPLCONFIGDIR="$JOB_SCRATCH/.matplotlib"

# A log file is not a terminal: one progress line every 30 s, not ten a second.
export TQDM_MININTERVAL=30

mkdir -p "$WORK"
echo "job $SLURM_JOB_ID on $(hostname), started $(date "+%F %T"), ${SLURM_GPUS_ON_NODE:-0} GPU(s), $OMP_NUM_THREADS CPU(s)"
