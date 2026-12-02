#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Activate the paper2-ovd Conda environment first}"
export CUDA_HOME="$CONDA_PREFIX"
export MAX_JOBS="${MAX_JOBS:-4}"
python -m pip install 'pip==24.3.1' 'setuptools==68.2.2'
python -m pip install 'torch==2.1.2+cu118' 'torchvision==0.16.2+cu118' \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-deps 'xformers==0.0.23.post1+cu118' \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation --no-deps ./models/ops
python -c "import torch, torchvision, MultiScaleDeformableAttention; print(torch.__version__, torch.cuda.is_available())"
