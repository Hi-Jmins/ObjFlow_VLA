#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh

LOG=/root/workspace/ObjFlow_VLA/outputs/logs/watchdog.log
SCRIPTS=/root/workspace/ObjFlow_VLA/scripts
LOGS=/root/workspace/ObjFlow_VLA/outputs/logs
RUNS=/root/workspace/ObjFlow_VLA/outputs/runs
CKPT_BASE="openvla-7b+libero_spatial_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--baseline_10pct_spatial"

log() { echo "[$(date +%Y-%m-%d\ %H:%M:%S)] $1" | tee -a $LOG; }

OFT_DONE=false
ATM_PREPROCESS_DONE=false
ATM_TRAIN_STARTED=false
OFT_EVAL_STARTED=false

log "Watchdog started. Monitoring OFT training + ATM preprocessing."

while true; do
    # Check OFT training
    if [ "$OFT_DONE" = false ]; then
        if ! tmux has-session -t train_baseline 2>/dev/null; then
            FINAL_CKPT="$RUNS/${CKPT_BASE}--10000_chkpt"
            if [ -d "$FINAL_CKPT" ]; then
                log "OFT training COMPLETE. Final checkpoint: $FINAL_CKPT"
                OFT_DONE=true
            else
                LATEST=$(ls -d $RUNS/${CKPT_BASE}--*_chkpt 2>/dev/null | sort | tail -1)
                log "WARNING: OFT session ended. Latest checkpoint: $LATEST"
                OFT_DONE=true
            fi
        else
            STEP=$(grep -oP "\d+/10005" $LOGS/resume_baseline_10pct.log 2>/dev/null | tail -1)
            log "OFT training: step $STEP"
        fi
    fi

    # Check ATM preprocessing
    if [ "$ATM_PREPROCESS_DONE" = false ]; then
        if ! tmux has-session -t atm_preprocess 2>/dev/null; then
            if grep -q "COMPLETE" $LOGS/atm_preprocess.log 2>/dev/null; then
                log "ATM preprocessing COMPLETE."
                ATM_PREPROCESS_DONE=true
            else
                log "WARNING: ATM preprocess ended unexpectedly."
                tail -3 $LOGS/atm_preprocess.log 2>/dev/null | while read line; do log "  $line"; done
                ATM_PREPROCESS_DONE=true
            fi
        else
            PROGRESS=$(grep -oP "\d+%" $LOGS/atm_preprocess.log 2>/dev/null | tail -1)
            log "ATM preprocessing: $PROGRESS"
        fi
    fi

    # Auto-chain: Start OFT eval
    if [ "$OFT_DONE" = true ] && [ "$OFT_EVAL_STARTED" = false ]; then
        log "Launching OFT evaluation..."
        tmux new-session -d -s eval_oft "bash $SCRIPTS/eval_oft_final.sh 2>&1 | tee $LOGS/eval_oft_final.log"
        OFT_EVAL_STARTED=true
        log "OFT eval started in tmux:eval_oft"
    fi

    # Auto-chain: Start ATM training when both ready and OFT eval done
    if [ "$OFT_DONE" = true ] && [ "$ATM_PREPROCESS_DONE" = true ] && [ "$ATM_TRAIN_STARTED" = false ]; then
        if tmux has-session -t eval_oft 2>/dev/null; then
            log "Waiting for OFT eval to finish before ATM training..."
        else
            log "Launching ATM policy training..."
            tmux new-session -d -s atm_train "bash $SCRIPTS/train_atm_policy.sh 2>&1 | tee $LOGS/train_atm_policy.log"
            ATM_TRAIN_STARTED=true
            log "ATM training started in tmux:atm_train"
        fi
    fi

    # Exit when ATM training launched
    if [ "$ATM_TRAIN_STARTED" = true ]; then
        log "All tasks launched. Watchdog exiting."
        exit 0
    fi

    sleep 300
done
