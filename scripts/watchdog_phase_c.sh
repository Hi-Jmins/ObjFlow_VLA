#!/bin/bash
# Watchdog: 监控预处理进度，完成后自动启动 Phase C pipeline
# tmux new-session -d -s watchdog 'bash /root/workspace/ObjFlow_VLA/scripts/watchdog_phase_c.sh'

PROJECT_ROOT=/root/workspace/ObjFlow_VLA
ATM_ROOT=$PROJECT_ROOT/third_party/ATM
LOG=$PROJECT_ROOT/outputs/logs/watchdog_phase_c.log

check_preprocess() {
    local data_dir=$1
    local label=$2
    local task_count=0
    local total_demos=0

    for task_dir in $data_dir/libero_spatial/*_demo; do
        [ -d "$task_dir" ] || continue
        local demo_count=$(ls $task_dir/demo_*.hdf5 2>/dev/null | wc -l)
        if [ "$demo_count" -ge 50 ]; then
            task_count=$((task_count + 1))
        fi
        total_demos=$((total_demos + demo_count))
    done

    echo "[$label] $task_count/10 complete tasks ($total_demos total demos)"

    if [ "$task_count" -ge 10 ]; then
        echo "[$label] COMPLETE!"
        return 0
    fi
    return 1
}

ATM_DONE=false
OC_DONE=false

echo "=== Watchdog Phase C started: $(date) ===" | tee -a $LOG

while true; do
    echo "--- Check $(date) ---" | tee -a $LOG

    # Check ATM
    if [ "$ATM_DONE" = false ]; then
        ATM_STATUS=$(check_preprocess $ATM_ROOT/data/atm_libero "ATM" 2>&1)
        echo "$ATM_STATUS" | tee -a $LOG
        if echo "$ATM_STATUS" | grep -q "COMPLETE"; then
            ATM_DONE=true
            echo "Launching ATM pipeline on GPU 4..." | tee -a $LOG
            tmux new-session -d -s atm_pipeline "bash -c 'bash $PROJECT_ROOT/scripts/phase_c_pipeline.sh atm 2>&1 | tee $PROJECT_ROOT/outputs/logs/atm_pipeline.log'"
        fi
    fi

    # Check OC
    if [ "$OC_DONE" = false ]; then
        OC_STATUS=$(check_preprocess $ATM_ROOT/data/atm_libero_oc "OC" 2>&1)
        echo "$OC_STATUS" | tee -a $LOG
        if echo "$OC_STATUS" | grep -q "COMPLETE"; then
            OC_DONE=true
            echo "Launching OC pipeline on GPU 3..." | tee -a $LOG
            tmux new-session -d -s oc_pipeline "bash -c 'bash $PROJECT_ROOT/scripts/phase_c_pipeline.sh oc 2>&1 | tee $PROJECT_ROOT/outputs/logs/oc_pipeline.log'"
        fi
    fi

    # Both done?
    if [ "$ATM_DONE" = true ] && [ "$OC_DONE" = true ]; then
        echo "Both pipelines launched! Watchdog exiting: $(date)" | tee -a $LOG
        break
    fi

    sleep 300  # Check every 5 minutes
done
