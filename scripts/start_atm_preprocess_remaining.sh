#!/bin/bash
# ATM 原版预处理: 补全剩余 tasks, GPU 4
# 已有 4 tasks 的用 --skip_exist True 跳过
# tmux new-session -d -s atm_preprocess_full 'bash /root/workspace/ObjFlow_VLA/scripts/start_atm_preprocess_remaining.sh'

set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm
cd /root/workspace/ObjFlow_VLA/third_party/ATM

export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890

echo "=== ATM Full Preprocessing (补全 6 remaining tasks) ==="
echo "Start: $(date)"
echo "GPU: 4"

CUDA_VISIBLE_DEVICES=4 python scripts/preprocess_libero.py \
    --root ./data/libero/ \
    --save ./data/atm_libero/ \
    --suite libero_spatial \
    --skip_exist True \
    2>&1 | tee /root/workspace/ObjFlow_VLA/outputs/logs/atm_preprocess_full.log

echo "=== ATM Preprocessing Done: $(date) ==="
