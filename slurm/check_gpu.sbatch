#!/bin/bash
#SBATCH --job-name=refgrade-check
#SBATCH --partition=research
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/logs/%x-%j.out

# Confirms the environment can use the B200, then runs the test suite on the
# GPU node. Run it once after setup_venv.sbatch.
#
#     sbatch slurm/check_gpu.sbatch

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" -u - <<'EOF'
import torch

from refgrade.model import RefGradeNet
from refgrade.pipeline import render

archs = torch.cuda.get_arch_list()
print("torch", torch.__version__, "| kernels for", archs, "| GPUs visible:", torch.cuda.device_count())
assert torch.cuda.is_available(), "PyTorch cannot see a GPU"
assert "sm_100" in archs, "this PyTorch build has no kernels for the B200 (it needs a cu128 or newer wheel)"

model = RefGradeNet(pretrained=False).cuda()
photo = torch.rand(8, 3, 256, 256, device="cuda")
render(photo, model(photo, photo.flip(0))).mean().backward()
print("forward and backward through the edit pipeline: ok on", torch.cuda.get_device_name(0))
EOF

"$PY" -m pytest -q
