#!/bin/bash
set -e
export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890

cd /root/workspace/ObjFlow_VLA/third_party/ATM
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm

echo '=== Starting LIBERO-Spatial preprocessing (GPU 3) ==='
CUDA_VISIBLE_DEVICES=3 python -m scripts.preprocess_libero   --root ./data/libero/ --save ./data/atm_libero/ --suite libero_spatial

echo '=== Splitting dataset ==='
python -m scripts.split_libero_dataset --folder ./data/atm_libero/

echo '=== ATM preprocessing COMPLETE ==='
