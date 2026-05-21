#!/bin/bash
# Phase C 完整 pipeline: 预处理完成后的 split → TT训练 → Policy训练 → Eval
# 分两部分: ATM 原版 和 OC-ATM，各自独立运行
#
# 用法:
#   bash phase_c_pipeline.sh atm    # ATM 原版 pipeline
#   bash phase_c_pipeline.sh oc     # OC-ATM pipeline
#
# 前置条件: 预处理已完成 (atm_libero/ 或 atm_libero_oc/ 下有全 10 tasks)

set -e

MODE=${1:?Usage: bash phase_c_pipeline.sh [atm|oc]}
PROJECT_ROOT=/root/workspace/ObjFlow_VLA
ATM_ROOT=$PROJECT_ROOT/third_party/ATM
LOG_DIR=$PROJECT_ROOT/outputs/logs

source /root/miniconda3/etc/profile.d/conda.sh

if [ "$MODE" = "atm" ]; then
    DATA_DIR=$ATM_ROOT/data/atm_libero
    EXP_TAG="atm-full-libero-spatial"
    POLICY_TAG="atm-policy-spatial-10pct-full"
    GPU=4
elif [ "$MODE" = "oc" ]; then
    DATA_DIR=$ATM_ROOT/data/atm_libero_oc
    EXP_TAG="oc-libero-spatial"
    POLICY_TAG="oc-atm-policy-spatial-10pct"
    GPU=3
else
    echo "Unknown mode: $MODE. Use 'atm' or 'oc'"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=$GPU

echo "============================================"
echo "Phase C Pipeline: $MODE"
echo "Data: $DATA_DIR"
echo "GPU: $GPU"
echo "Started: $(date)"
echo "============================================"

# ============ Step 1: Data Split ============
echo ""
echo "[Step 1/4] Data Split"

conda activate atm
cd $ATM_ROOT
export PYTHONPATH=.

# 检查全 10 tasks 是否都有 50 demos
TASK_COUNT=$(ls -d $DATA_DIR/libero_spatial/*_demo 2>/dev/null | wc -l)
echo "Found $TASK_COUNT tasks"
if [ "$TASK_COUNT" -lt 10 ]; then
    echo "ERROR: Only $TASK_COUNT tasks found, need 10. Preprocess not complete."
    exit 1
fi

for task_dir in $DATA_DIR/libero_spatial/*_demo; do
    demo_count=$(ls $task_dir/demo_*.hdf5 2>/dev/null | wc -l)
    task_name=$(basename $task_dir)
    if [ "$demo_count" -lt 50 ]; then
        echo "ERROR: $task_name has only $demo_count demos, need 50"
        exit 1
    fi
done
echo "All 10 tasks have 50 demos each. ✓"

# Run split (creates train/val + bc_train_5 etc.)
python scripts/split_libero_dataset.py --folder $DATA_DIR
echo "[Step 1/4] Done"

# ============ Step 2: Train Track Transformer ============
echo ""
echo "[Step 2/4] Training Track Transformer (1001 epochs)"
echo "Start: $(date)"

# Wandb disabled for now
export WANDB_MODE=disabled

python -m scripts.train_libero_track_transformer \
    experiment=$EXP_TAG \
    train_gpus=[0] \
    train_dataset=$DATA_DIR/libero_spatial \
    val_dataset=$DATA_DIR/libero_spatial \
    batch_size=512 \
    epochs=1001 \
    dry=false \
    2>&1 | tee $LOG_DIR/${MODE}_track_transformer.log

# Find latest TT checkpoint
TT_DIR=$(ls -td $ATM_ROOT/results/track_transformer/*${EXP_TAG}* 2>/dev/null | head -1)
if [ -z "$TT_DIR" ]; then
    echo "ERROR: TT checkpoint not found"
    exit 1
fi
echo "TT checkpoint: $TT_DIR"
echo "[Step 2/4] Done: $(date)"

# ============ Step 3: Train Policy ============
echo ""
echo "[Step 3/4] Training Policy (101 epochs, 10% = 5 demos/task)"
echo "Start: $(date)"

export MUJOCO_GL=disable

python -m scripts.train_libero_policy_atm \
    experiment=$POLICY_TAG \
    train_gpus=[0] \
    suite_name=libero_spatial \
    data.dataset.src_data_dir=$DATA_DIR/libero_spatial \
    data.dataset.val_data_dir=$DATA_DIR/libero_spatial \
    track_cfg.model_path=$TT_DIR \
    NUM_DEMOS=5 \
    batch_size=32 \
    epochs=101 \
    dry=true \
    2>&1 | tee $LOG_DIR/${MODE}_policy.log

echo "[Step 3/4] Done: $(date)"

# ============ Step 4: Evaluation ============
echo ""
echo "[Step 4/4] Evaluation (10 tasks × 20 rollouts)"
echo "Start: $(date)"

conda activate libero_eval
export MUJOCO_GL=egl

POLICY_DIR=$(ls -td $ATM_ROOT/results/policy/*${POLICY_TAG}* 2>/dev/null | head -1)
if [ -z "$POLICY_DIR" ]; then
    echo "ERROR: Policy checkpoint not found"
    exit 1
fi
echo "Policy dir: $POLICY_DIR"

# Eval all 10 tasks
python -m scripts.eval_libero_policy \
    --suite libero_spatial \
    --exp-dir $POLICY_DIR \
    --num-rollouts 20 \
    2>&1 | tee $LOG_DIR/${MODE}_eval.log

echo "[Step 4/4] Done: $(date)"

echo ""
echo "============================================"
echo "Phase C Pipeline ($MODE) COMPLETE"
echo "Finished: $(date)"
echo "============================================"
