#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh

LOG=/root/workspace/ObjFlow_VLA/outputs/logs/watchdog_v2.log
SCRIPTS=/root/workspace/ObjFlow_VLA/scripts
LOGS=/root/workspace/ObjFlow_VLA/outputs/logs
RUNS=/root/workspace/ObjFlow_VLA/outputs/runs
CKPT_BASE="openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--baseline_10pct_spatial"

log() { echo "[$(date +%Y-%m-%d\ %H:%M:%S)] $1" | tee -a $LOG; }

OFT_DONE=false
OFT_EVAL_STARTED=false

log "Watchdog v2 started. Monitoring OFT resume training."

while true; do
    if [ "$OFT_DONE" = false ]; then
        if ! tmux has-session -t train_baseline 2>/dev/null; then
            FINAL_CKPT="$RUNS/${CKPT_BASE}--10000_chkpt"
            if [ -d "$FINAL_CKPT" ]; then
                log "OFT training COMPLETE. Final checkpoint: $FINAL_CKPT"
                OFT_DONE=true
            else
                LATEST=$(ls -d $RUNS/${CKPT_BASE}--*_chkpt 2>/dev/null | sort | tail -1)
                log "WARNING: OFT session ended but 10000_chkpt not found. Latest: $LATEST"
                OFT_DONE=true
            fi
        else
            STEP=$(grep -oP '\d+/10005' $LOGS/resume_baseline_from6k.log 2>/dev/null | tail -1)
            log "OFT training: step $STEP"
        fi
    fi

    if [ "$OFT_DONE" = true ] && [ "$OFT_EVAL_STARTED" = false ]; then
        FINAL_CKPT="$RUNS/${CKPT_BASE}--10000_chkpt"
        if [ -d "$FINAL_CKPT" ]; then
            log "Launching OFT evaluation..."
            tmux new-session -d -s eval_oft "bash $SCRIPTS/eval_oft_final.sh 2>&1 | tee $LOGS/eval_oft_final_v2.log"
            OFT_EVAL_STARTED=true
            log "OFT eval started in tmux:eval_oft"
        else
            log "Skipping eval - 10000_chkpt not found. Manual intervention needed."
            OFT_EVAL_STARTED=true
        fi
    fi

    if [ "$OFT_DONE" = true ] && [ "$OFT_EVAL_STARTED" = true ]; then
        log "All tasks handled. Watchdog v2 exiting."
        exit 0
    fi

    sleep 300
done
