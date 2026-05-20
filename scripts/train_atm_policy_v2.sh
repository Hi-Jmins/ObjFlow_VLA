#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm

export MUJOCO_GL=disable
export CUDA_VISIBLE_DEVICES=6,7
export TOKENIZERS_PARALLELISM=false

cd /root/workspace/ObjFlow_VLA/third_party/ATM

SUITE=libero_spatial
ROOT=./data/atm_libero
NUM_DEMOS=5

echo '=== Training ATM policy (libero_spatial, 5 demos = 10%) ==='

python -m engine.train_bc --config-name=libero_vilt   train_gpus="[0,1]"   experiment=atm-policy_libero-spatial_demo5_10pct   "train_dataset=['//pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo/bc_train_','//pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo/bc_train_','//pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo/bc_train_','//pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo/bc_train_']"   "val_dataset=['//pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo/val','//pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo/val','//pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo/val','//pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo/val']"   model_cfg.track_cfg.track_fn=results/track_transformer/libero_track_transformer_libero-spatial/   model_cfg.track_cfg.use_zero_track=False   model_cfg.spatial_transformer_cfg.use_language_token=False   model_cfg.temporal_transformer_cfg.use_language_token=False   seed=0

echo '=== ATM POLICY TRAINING COMPLETE ==='
