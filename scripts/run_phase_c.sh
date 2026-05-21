#!/bin/bash
# Phase C: OC-ATM 完整流程
# 用法: bash scripts/run_phase_c.sh
# 在 tmux session 中运行: tmux new-session -d -s phase_c 'bash /root/workspace/ObjFlow_VLA/scripts/run_phase_c.sh'

set -e

export CUDA_VISIBLE_DEVICES=3
export MUJOCO_GL=egl
PROJECT_ROOT=/root/workspace/ObjFlow_VLA
ATM_ROOT=$PROJECT_ROOT/third_party/ATM
LOG_DIR=$PROJECT_ROOT/outputs/logs

mkdir -p $LOG_DIR

echo "============================================"
echo "Phase C: OC-ATM Pipeline"
echo "Started at: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================"

# ============ Step 1: OC Preprocessing (SAM2 + CoTracker) ============
echo ""
echo "[Step 1/4] OC Preprocessing: SAM2 segmentation + CoTracker tracking"
echo "Start: $(date)"

cd $ATM_ROOT

source /root/miniconda3/etc/profile.d/conda.sh
conda activate flow_extract

python $PROJECT_ROOT/scripts/preprocess_libero_oc.py \
    --root ./data/libero/ \
    --save ./data/atm_libero_oc/ \
    --suite libero_spatial \
    --sam2_checkpoint $PROJECT_ROOT/checkpoints/sam2.1_hiera_large.pt \
    --sam2_config "sam2.1/sam2.1_hiera_l.yaml" \
    --gpu 3 \
    --skip_exist False \
    2>&1 | tee $LOG_DIR/oc_preprocess.log

echo "[Step 1/4] Done at: $(date)"

# ============ Step 2: Data Split ============
echo ""
echo "[Step 2/4] Generating train/val splits"

conda activate atm

cd $ATM_ROOT

python scripts/split_libero_dataset.py \
    --root ./data/atm_libero_oc/ \
    --suite libero_spatial \
    2>&1 | tee $LOG_DIR/oc_split.log

echo "[Step 2/4] Done at: $(date)"

# ============ Step 3: Train OC Track Transformer ============
echo ""
echo "[Step 3/4] Training OC Track Transformer (1001 epochs)"
echo "Start: $(date)"

export CUDA_VISIBLE_DEVICES=3

python -m scripts.train_libero_track_transformer \
    experiment=oc-libero-spatial \
    train_gpus=[0] \
    train_dataset=./data/atm_libero_oc/libero_spatial \
    val_dataset=./data/atm_libero_oc/libero_spatial \
    batch_size=512 \
    epochs=1001 \
    wandb.project=atm_libero \
    wandb.name=oc_track_transformer \
    dry=false \
    2>&1 | tee $LOG_DIR/oc_track_transformer.log

# Find the latest TT checkpoint
TT_DIR=$(ls -td $ATM_ROOT/results/track_transformer/*oc-libero-spatial* 2>/dev/null | head -1)
echo "Track Transformer saved to: $TT_DIR"

echo "[Step 3/4] Done at: $(date)"

# ============ Step 4: Train OC Policy ============
echo ""
echo "[Step 4/4] Training OC Policy (101 epochs, 10% data = 5 demos/task)"
echo "Start: $(date)"

# Find bc_train_5 split
POLICY_DATA=$ATM_ROOT/data/atm_libero_oc/libero_spatial

python -m scripts.train_libero_policy_atm \
    experiment=oc-atm-policy-spatial-10pct \
    train_gpus=[0] \
    suite_name=libero_spatial \
    data.dataset.src_data_dir=$POLICY_DATA \
    data.dataset.val_data_dir=$POLICY_DATA \
    data.dataset.task_embedding_dir=$POLICY_DATA \
    track_cfg.model_path=$TT_DIR \
    NUM_DEMOS=5 \
    batch_size=32 \
    epochs=101 \
    dry=true \
    2>&1 | tee $LOG_DIR/oc_policy.log

echo "[Step 4/4] Done at: $(date)"

echo ""
echo "============================================"
echo "Phase C Pipeline Complete!"
echo "Finished at: $(date)"
echo "============================================"
echo ""
echo "Next: Run evaluation with scripts/eval_oc_atm.sh"
