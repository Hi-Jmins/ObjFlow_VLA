#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=7

cd /root/workspace/ObjFlow_VLA/third_party/openvla-oft

CKPT_DIR=/root/workspace/ObjFlow_VLA/outputs/runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--baseline_10pct_spatial--10000_chkpt

echo '=== Evaluating OFT 10% final checkpoint (10000 steps) ==='
python experiments/robot/libero/run_libero_eval.py     --pretrained_checkpoint $CKPT_DIR     --task_suite_name libero_spatial     --num_trials_per_task 10     --center_crop True     --use_l1_regression True     --use_proprio True     --num_images_in_input 2     --lora_rank 32     --num_open_loop_steps 8     --seed 7     --local_log_dir /root/workspace/ObjFlow_VLA/outputs/logs/eval_oft_10pct_final

echo '=== OFT EVAL COMPLETE ==='
