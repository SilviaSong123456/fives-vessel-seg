#!/usr/bin/env bash
# Install dependencies (PyTorch is expected to be pre-installed, e.g. on Colab) and print the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())" \
  || { echo "Install PyTorch first: https://pytorch.org/get-started/locally/"; exit 1; }
pip install -q -r requirements.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no NVIDIA GPU visible"
