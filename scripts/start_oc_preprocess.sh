#!/bin/bash
# OC-ATM 预处理: 全 10 tasks, GPU 3
# tmux new-session -d -s oc_preprocess 'bash /root/workspace/ObjFlow_VLA/scripts/start_oc_preprocess.sh'

set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate flow_extract
cd /root/workspace/ObjFlow_VLA/third_party/ATM

export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890

echo "=== OC-ATM Preprocessing ==="
echo "Start: $(date)"
echo "GPU: 3"
echo "Tasks: all 10 libero_spatial"

CUDA_VISIBLE_DEVICES=3 python /root/workspace/ObjFlow_VLA/scripts/preprocess_libero_oc.py \
    --root ./data/libero/ \
    --save ./data/atm_libero_oc/ \
    --suite libero_spatial \
    --sam2_checkpoint /root/workspace/ObjFlow_VLA/checkpoints/sam2.1_hiera_large.pt \
    --gpu 3 \
    --skip_exist False \
    2>&1 | tee /root/workspace/ObjFlow_VLA/outputs/logs/oc_preprocess.log

echo "=== OC-ATM Preprocessing Done: $(date) ==="
