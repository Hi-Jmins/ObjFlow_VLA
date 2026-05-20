#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=3,4,5,6,7
export TOKENIZERS_PARALLELISM=false

cd /root/workspace/ObjFlow_VLA/third_party/ATM

echo "=== Training ATM policy (libero_spatial, 5 demos = 10%) ==="
python /root/workspace/ObjFlow_VLA/scripts/train_atm_policy.py
echo "=== ATM POLICY TRAINING COMPLETE ==="
