#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=3,4,5
export WANDB_MODE=disabled

cd /root/workspace/ObjFlow_VLA/third_party/openvla-oft

torchrun --standalone --nnodes 1 --nproc-per-node 3 vla-scripts/finetune.py \
  --vla_path /root/workspace/ObjFlow_VLA/outputs/runs/openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--baseline_10pct_spatial--6000_chkpt \
  --data_root_dir /root/workspace/ObjFlow_VLA/data/modified_libero_rlds \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir /root/workspace/ObjFlow_VLA/outputs/runs \
  --use_l1_regression True --use_diffusion False --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --batch_size 2 --grad_accumulation_steps 4 \
  --learning_rate 5e-4 --num_steps_before_decay 20000 \
  --max_steps 10005 --save_freq 2000 \
  --save_latest_checkpoint_only False \
  --merge_lora_during_training False \
  --image_aug True --lora_rank 32 \
  --shuffle_buffer_size 10000 --episode_subsample_ratio 0.1 \
  --resume True --resume_step 6000 \
  --wandb_entity dummy --wandb_project dummy \
  --run_id_note baseline_10pct_spatial \
  2>&1 | tee /root/workspace/ObjFlow_VLA/outputs/logs/resume_baseline_from6k.log
