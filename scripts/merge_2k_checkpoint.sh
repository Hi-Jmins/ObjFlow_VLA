#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft

export CUDA_VISIBLE_DEVICES=0

cd /root/workspace/ObjFlow_VLA/third_party/openvla-oft

python vla-scripts/merge_lora_weights_and_save.py     --base_checkpoint /root/workspace/ObjFlow_VLA/checkpoints/openvla-7b     --lora_finetuned_checkpoint_dir /root/workspace/ObjFlow_VLA/outputs/runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--baseline_10pct_spatial--2000_chkpt

echo "========================================"
echo "MERGE COMPLETE"
echo "========================================"
