#!/bin/bash
export http_proxy=http://172.17.0.1:7890
export https_proxy=http://172.17.0.1:7890
LOG=/root/workspace/ObjFlow_VLA/download.log
PIP=/root/miniconda3/envs/objflow/bin/pip
PY=/root/miniconda3/envs/objflow/bin/python
HF=/root/miniconda3/envs/objflow/bin/huggingface-cli
CKPT=/root/workspace/ObjFlow_VLA/checkpoints
DATA=/root/workspace/ObjFlow_VLA/data/libero

echo "[$(date)] ===== DOWNLOAD ALL START =====" > $LOG

# --- Step 1: SAM2 checkpoint ---
echo "[$(date)] [1/4] Downloading SAM2 checkpoint..." >> $LOG
mkdir -p $CKPT
wget -q --show-progress https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -O $CKPT/sam2.1_hiera_large.pt >> $LOG 2>&1
if [ -f $CKPT/sam2.1_hiera_large.pt ]; then
    echo "[$(date)] [1/4] SAM2 DONE - $(du -h $CKPT/sam2.1_hiera_large.pt | cut -f1)" >> $LOG
else
    echo "[$(date)] [1/4] SAM2 FAILED" >> $LOG
fi

# --- Step 2: CoTracker checkpoint ---
echo "[$(date)] [2/4] Downloading CoTracker checkpoint..." >> $LOG
wget -q --show-progress https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth -O $CKPT/cotracker3.pth >> $LOG 2>&1
if [ -f $CKPT/cotracker3.pth ]; then
    echo "[$(date)] [2/4] CoTracker DONE - $(du -h $CKPT/cotracker3.pth | cut -f1)" >> $LOG
else
    echo "[$(date)] [2/4] CoTracker FAILED" >> $LOG
fi

# --- Step 3: LIBERO datasets (4 suites from Box.com) ---
echo "[$(date)] [3/4] Downloading LIBERO datasets..." >> $LOG
mkdir -p $DATA

echo "[$(date)]   Downloading libero_spatial..." >> $LOG
wget -q https://utexas.box.com/shared/static/04k94hyizn4huhbv5sz4ev9p2h1p6s7f.zip -O /tmp/libero_spatial.zip >> $LOG 2>&1
unzip -qo /tmp/libero_spatial.zip -d $DATA >> $LOG 2>&1 && rm /tmp/libero_spatial.zip
echo "[$(date)]   libero_spatial done" >> $LOG

echo "[$(date)]   Downloading libero_object..." >> $LOG
wget -q https://utexas.box.com/shared/static/avkklgeq0e1dgzxz52x488whpu8mgspk.zip -O /tmp/libero_object.zip >> $LOG 2>&1
unzip -qo /tmp/libero_object.zip -d $DATA >> $LOG 2>&1 && rm /tmp/libero_object.zip
echo "[$(date)]   libero_object done" >> $LOG

echo "[$(date)]   Downloading libero_goal..." >> $LOG
wget -q https://utexas.box.com/shared/static/iv5e4dos8yy2b212pkzkpxu9wbdgjfeg.zip -O /tmp/libero_goal.zip >> $LOG 2>&1
unzip -qo /tmp/libero_goal.zip -d $DATA >> $LOG 2>&1 && rm /tmp/libero_goal.zip
echo "[$(date)]   libero_goal done" >> $LOG

echo "[$(date)]   Downloading libero_100..." >> $LOG
wget -q https://utexas.box.com/shared/static/cv73j8zschq8auh9npzt876fdc1akvmk.zip -O /tmp/libero_100.zip >> $LOG 2>&1
unzip -qo /tmp/libero_100.zip -d $DATA >> $LOG 2>&1 && rm /tmp/libero_100.zip
echo "[$(date)]   libero_100 done" >> $LOG

echo "[$(date)] [3/4] LIBERO ALL DONE - $(du -sh $DATA | cut -f1)" >> $LOG

# --- Step 4: OpenVLA-7B ---
echo "[$(date)] [4/4] Downloading OpenVLA-7B (this will take a while)..." >> $LOG
$PIP install -q huggingface_hub >> $LOG 2>&1
$HF download openvla/openvla-7b --local-dir $CKPT/openvla-7b >> $LOG 2>&1
if [ -d $CKPT/openvla-7b ]; then
    echo "[$(date)] [4/4] OpenVLA-7B DONE - $(du -sh $CKPT/openvla-7b | cut -f1)" >> $LOG
else
    echo "[$(date)] [4/4] OpenVLA-7B FAILED" >> $LOG
fi

echo "[$(date)] ===== ALL DOWNLOADS COMPLETE =====" >> $LOG
echo "[$(date)] Disk usage:" >> $LOG
du -sh $CKPT/* $DATA/* >> $LOG 2>&1
