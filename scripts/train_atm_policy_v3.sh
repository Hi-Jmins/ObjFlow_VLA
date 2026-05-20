#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm

export MUJOCO_GL=disable
export CUDA_VISIBLE_DEVICES=6
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

cd /root/workspace/ObjFlow_VLA/third_party/ATM

echo "=== Training ATM policy (libero_spatial, 5 demos = 10%) ==="

python /root/workspace/ObjFlow_VLA/scripts/train_atm_policy.py

echo "=== ATM POLICY TRAINING COMPLETE ==="
