#!/bin/bash
set -e
export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890

cd /root/workspace/ObjFlow_VLA/third_party/ATM
source /root/miniconda3/etc/profile.d/conda.sh

echo '=== [1/6] Initializing git submodules ==='
git submodule update --init --recursive

echo '=== [2/6] Creating ATM conda environment ==='
conda env create -f environment.yml -y 2>&1 || echo 'Environment may already exist, trying activate...'
conda activate atm

echo '=== [3/6] Installing robosuite & robomimic ==='
pip install -e third_party/robosuite/
pip install -e third_party/robomimic/

echo '=== [4/6] Setting up CoTracker v2 cache ==='
if [ ! -d ~/.cache/torch/hub/facebookresearch_co-tracker_main ]; then
    git clone https://github.com/facebookresearch/co-tracker.git ~/.cache/torch/hub/facebookresearch_co-tracker_main/
fi

echo '=== [5/6] Downloading ATM released checkpoints ==='
pip install gdown
if [ ! -d results/track_transformer ]; then
    gdown 'https://drive.google.com/uc?id=1lG2hNG_-Etu2TG7XbGxOD40Gorj2DtLw'
    mkdir -p results
    unzip -o atm_release_checkpoints.zip -d results/
    rm -f atm_release_checkpoints.zip
else
    echo 'Checkpoints already exist, skipping...'
fi

echo '=== [6/6] Linking LIBERO data & preprocessing ==='
ln -sf /root/workspace/ObjFlow_VLA/data/libero data/libero

# Preprocess LIBERO-Spatial with CoTracker (GPU 3)
echo '=== Starting LIBERO-Spatial preprocessing (GPU 3) ==='
CUDA_VISIBLE_DEVICES=3 python -m scripts.preprocess_libero   --root ./data/libero/ --save ./data/atm_libero/ --suite libero_spatial

echo '=== Splitting dataset ==='
python -m scripts.split_libero_dataset --folder ./data/atm_libero/

echo '=== ATM setup & preprocessing COMPLETE ==='
