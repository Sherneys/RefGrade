#!/bin/bash
#SBATCH --job-name=refgrade-venv
#SBATCH --partition=research
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/%x-%j.out

# Builds the Python environment in lab scratch from uv.lock. Run it once, and
# again whenever pyproject.toml or uv.lock changes. It asks for no GPU, so it
# starts almost at once.
#
#     sbatch slurm/setup_venv.sbatch
#
# It has to run as a job: /scratch cannot be written from the login node, and
# an environment built there would not start on the GPU node.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

export UV_PROJECT_ENVIRONMENT="$VENV"                   # put the environment here, not in ./.venv
export UV_PYTHON_INSTALL_DIR="$USER_SCRATCH/.uv-python" # if uv has to fetch Python 3.13

# A login shell, as in the cluster's own venv recipe, so that uv is on PATH.
bash -lc 'uv --version && uv sync --frozen --extra fivek --extra metrics'

"$PY" -c 'import torch, refgrade; print("torch", torch.__version__, "built for CUDA", torch.version.cuda)'
echo "environment ready at $VENV"
