#!/bin/bash
set -e
export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890
LOG=/root/workspace/ObjFlow_VLA/setup.log

echo "[$(date)] === Step 6a: Install co-tracker ===" >> $LOG
cd /root/workspace/ObjFlow_VLA/third_party/co-tracker
/root/miniconda3/envs/objflow/bin/pip install -e . >> $LOG 2>&1
echo "[$(date)] co-tracker DONE" >> $LOG

echo "[$(date)] === Step 7: Download LIBERO data ===" >> $LOG
cd /root/workspace/ObjFlow_VLA
/root/miniconda3/envs/objflow/bin/python -c "from libero.benchmark import get_libero_path; print(get_libero_path())" >> $LOG 2>&1 || true
echo "[$(date)] Checking LIBERO download method..." >> $LOG
/root/miniconda3/envs/objflow/bin/python -c "import libero; print(dir(libero))" >> $LOG 2>&1

echo "[$(date)] === Step 8a: Download SAM2 checkpoint ===" >> $LOG
mkdir -p /root/workspace/ObjFlow_VLA/checkpoints
cd /root/workspace/ObjFlow_VLA/checkpoints
wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -O sam2.1_hiera_large.pt >> $LOG 2>&1
echo "[$(date)] SAM2 checkpoint DONE" >> $LOG

echo "[$(date)] === Step 8b: Download CoTracker checkpoint ===" >> $LOG
wget -q https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth -O cotracker3.pth >> $LOG 2>&1
echo "[$(date)] CoTracker checkpoint DONE" >> $LOG

echo "[$(date)] === Step 8c: Download OpenVLA-7B ===" >> $LOG
/root/miniconda3/envs/objflow/bin/pip install huggingface_hub >> $LOG 2>&1
/root/miniconda3/envs/objflow/bin/huggingface-cli download openvla/openvla-7b --local-dir /root/workspace/ObjFlow_VLA/checkpoints/openvla-7b >> $LOG 2>&1
echo "[$(date)] OpenVLA-7B DONE" >> $LOG

echo "[$(date)] === ALL SETUP COMPLETE ===" >> $LOG
