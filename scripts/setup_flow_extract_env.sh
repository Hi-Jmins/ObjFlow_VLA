#!/bin/bash
# Setup flow_extract conda environment with tensorflow + pytorch + SAM2 + CoTracker
set -e

CONDA_BASE="/root/miniconda3"
ENV_NAME="flow_extract"
PROJECT_ROOT="/root/workspace/ObjFlow_VLA"

# Proxy for downloads
export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890

source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Create env if not exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment ${ENV_NAME} already exists, skipping creation"
else
    echo "Creating conda environment ${ENV_NAME}..."
    conda create -n ${ENV_NAME} python=3.10 -y
fi

conda activate ${ENV_NAME}

echo "Installing PyTorch..."
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

echo "Installing TensorFlow..."
pip install tensorflow==2.15.0 tensorflow-datasets

echo "Installing utilities..."
pip install opencv-python matplotlib h5py einops scipy tqdm imageio Pillow

echo "Installing SAM2..."
cd "${PROJECT_ROOT}/third_party/sam2" && pip install -e .

echo "Installing CoTracker..."
cd "${PROJECT_ROOT}/third_party/co-tracker" && pip install -e .

echo "Verifying installation..."
python -c "
import tensorflow as tf
import torch
import sam2
import cotracker
print(f'TensorFlow: {tf.__version__}')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPUs: {torch.cuda.device_count()}')
print('ALL OK')
"

echo "Environment ${ENV_NAME} setup complete!"
