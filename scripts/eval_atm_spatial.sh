#!/bin/bash
set -e
source /root/miniconda3/etc/profile.d/conda.sh
conda activate atm

export MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES=6,7

cd /root/workspace/ObjFlow_VLA/third_party/ATM

EXP_DIR=results/policy/0520_atm-policy_libero-spatial_demo5_10pct_0612_seed0
SUITE=libero_spatial
ROOT_DIR=./data/atm_libero

# Build task lists from data directory
TASK_DIRS=($(ls ${ROOT_DIR}/${SUITE}))
IFS=$'\n' TASK_DIRS=($(sort <<<"${TASK_DIRS[*]}"))
unset IFS

SUITE_LIST=()
TASK_LIST=()
ENV_META_LIST=()
for td in "${TASK_DIRS[@]}"; do
    SUITE_LIST+=("${SUITE}")
    TASK_LIST+=("${td//_demo/}")
    ENV_META_LIST+=("${ROOT_DIR}/${SUITE}/${td}/env_meta.json")
done

python -m engine.eval_mv_bc \
    --config-dir=${EXP_DIR} --config-name=config \
    hydra.run.dir=/tmp \
    +save_path=${EXP_DIR} \
    'train_gpus=[0]' \
    "env_cfg.env_name=${SUITE_LIST[*]}" \
    "env_cfg.task_name=${TASK_LIST[*]}" \
    "env_cfg.env_meta_fn=${ENV_META_LIST[*]}" \
    'env_cfg.render_gpu_ids=1' \
    'env_cfg.vec_env_num=10'

echo '=== ATM EVAL COMPLETE ==='
