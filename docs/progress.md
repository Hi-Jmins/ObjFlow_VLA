# ObjFlow-VLA 项目进度

## 服务器信息

| 项目 | 信息 |
|------|------|
| Host | Gradute-A100-8 |
| GPU | 8x NVIDIA A100 80GB PCIe |
| Hostname | 55c0e34a1d04 |
| 磁盘 | 82TB 总量, ~2.4TB 可用 (98% 使用) |
| 连接 | `ssh Gradute-A100-8` (密码 pbvr1234) |
| 代理 | `http://172.17.0.1:7890` (外网下载必须) |

---

## 路径总览

### 项目根目录

```
/root/workspace/ObjFlow_VLA/
```

### Conda 环境

```
--- objflow (自研代码用) ---
环境名: objflow
Python: 3.10.20
激活: conda activate objflow

--- openvla-oft (baseline 训练/评估用) ---
环境名: openvla-oft
Python: 3.10
激活: conda activate openvla-oft
关键包: torch 2.2.0+cu121, transformers 4.40.1 (custom fork),
        flash-attn 2.5.5, peft 0.11.1, tensorflow 2.15.0,
        robosuite 1.4.1, libero 0.1.0
注意: 必须 export MUJOCO_GL=egl (headless rendering)

--- flow_extract (物体流提取用) ---
环境名: flow_extract
Python: 3.10
激活: conda activate flow_extract
关键包: torch 2.2.0+cu121, tensorflow 2.15.0, tensorflow-datasets,
        sam2 (pip install -e), cotracker (pip install -e),
        opencv-python, h5py, datasets (HuggingFace)
用途: RLDS 读取 + SAM2 分割 + CoTracker 追踪
```

**已安装核心包:**
- PyTorch 2.2.0+cu121
- transformers 4.40.0
- peft 0.10.0
- accelerate 0.29.0
- wandb
- einops, scipy, opencv-python, matplotlib
- numpy 1.26.4 (降级兼容 PyTorch 2.2)

### 预训练权重 (Checkpoints)

```
/root/workspace/ObjFlow_VLA/checkpoints/
├── openvla-7b/                    # 15GB - OpenVLA 基础模型 (HuggingFace)
│   ├── model-00001-of-00003.safetensors
│   ├── model-00002-of-00003.safetensors
│   ├── model-00003-of-00003.safetensors
│   ├── config.json
│   ├── configuration_prismatic.py
│   ├── modeling_prismatic.py
│   ├── processing_prismatic.py
│   ├── tokenizer.json
│   └── ...
├── sam2.1_hiera_large.pt          # 857MB - SAM2 分割模型
└── cotracker3.pth                 # 97MB  - CoTracker3 追踪模型
```

### LIBERO 数据集

```
/root/workspace/ObjFlow_VLA/data/libero/
├── libero_spatial/                # 5.9GB - 10 tasks, 空间关系
├── libero_object/                 # 7.0GB - 10 tasks, 物体操控
├── libero_10/                     # 13GB  - 10 tasks (libero_100 测试集)
└── libero_90/                     # 63GB  - 90 tasks (libero_100 预训练集)
```

**总计: ~88GB (原始 HDF5)**

> 注: libero_goal 下载时可能未正确解压，需要检查。
> libero_100 解压后分为 libero_90 (预训练) + libero_10 (测试)。

```
/root/workspace/ObjFlow_VLA/data/modified_libero_rlds/  # RLDS 格式 (训练用)
├── libero_spatial_no_noops/   # 1.8GB - RLDS tfrecord
├── libero_object_no_noops/    # 2.7GB
├── libero_goal_no_noops/      # 1.8GB
└── libero_10_no_noops/        # 3.5GB
```

**总计: ~10GB (RLDS 格式, openvla-oft 训练用)**

### Third-Party 仓库

```
/root/workspace/ObjFlow_VLA/third_party/
├── openvla-oft/                   # 核心训练框架 (会深度修改)
├── ATM/                           # baseline 参考 (只读)
├── LIBERO/                        # 仿真环境 (已 pip install -e)
├── sam2/                          # 物体分割 (已 pip install -e)
└── co-tracker/                    # 点追踪 (已 pip install -e)
```

### SSv2 数据集

```
/root/workspace/ObjFlow_VLA/data/ssv2/
├── videos/
│   └── 20bn-something-something-v2/   # 220,847 个 .webm 文件 (~19.4GB)
└── labels/
    ├── labels.json                    # 174 个动作类别
    ├── train.json                     # 168,913 训练样本
    ├── validation.json                # 24,777 验证样本
    └── test.json                      # 27,157 测试样本
```

**视频格式:** webm (VP9), 320-428×240, 12fps, 17-55 frames/video

### Flow Labels (已提取)

```
/root/workspace/ObjFlow_VLA/data/flow_labels/
└── libero_spatial/                    # 100 episodes
    ├── episode_0000.npz ~ episode_0099.npz
    ├── extraction_summary.json
    └── quality_report.json
```

### 自研代码

```
/root/workspace/ObjFlow_VLA/src/
├── models/                        # 模型定义 (待实现)
├── data/
│   ├── preprocessing/
│   │   ├── dump_rlds_frames.py    # RLDS → JPEG 文件夹
│   │   ├── extract_object_flow.py # SAM2+CoTracker flow 提取
│   │   ├── download_ssv2.py       # SSv2 下载 (HuggingFace)
│   │   ├── download_ssv2.sh       # SSv2 下载 (wget)
│   │   └── check_ssv2.py          # SSv2 数据验证
│   └── dataloaders/               # 数据加载 (待实现)
├── baselines/                     # 对比方法 (待实现)
├── evaluation/                    # 评估脚本 (待实现)
└── analysis/
    ├── visualize_flow.py          # Flow 可视化 overlay
    └── flow_quality_check.py      # Go/No-Go 质量检查
```

### 其他目录

```
/root/workspace/ObjFlow_VLA/
├── configs/                       # 训练配置
│   └── ablations/
├── scripts/                       # 训练/评估入口
├── outputs/
│   ├── logs/                      # 训练日志
│   └── runs/                      # 实验输出
└── docs/                          # 文档
```

---

## Week 1 进度 (2026-05-17)

### Day 1 Checklist

- [x] 服务器 SSH 配置 + Claude 免密连接
- [x] 基础工具安装 (git, wget, curl, tmux, htop...)
- [x] Miniconda 安装 + conda 环境创建 (objflow, Python 3.10)
- [x] PyTorch 2.2.0 + CUDA 12.1 安装验证 (8 GPU 全部检测到)
- [x] 核心 Python 依赖安装 (transformers, peft, accelerate, wandb...)
- [x] 项目目录结构创建
- [x] 5 个 third-party 仓库克隆
- [x] LIBERO / SAM2 / CoTracker 源码安装
- [x] LIBERO 数据集下载 (4 suites, ~88GB)
- [x] SAM2 checkpoint 下载 (857MB)
- [x] CoTracker checkpoint 下载 (97MB)
- [x] OpenVLA-7B 预训练权重下载 (15GB)
- [ ] 检查 libero_goal 数据是否完整
- [ ] 跑通 LIBERO 评估 (random policy, 确认环境正确)
- [x] 阅读 OpenVLA-OFT 训练代码, 理解数据 pipeline

### Day 2 Checklist (2026-05-18)

- [x] 创建独立 conda 环境 `openvla-oft` (按 SETUP.md)
- [x] 安装 PyTorch 2.2.0+cu121, transformers fork, flash-attn 2.5.5, LIBERO, robosuite
- [x] 下载 RLDS 格式 LIBERO 数据集 (~10GB, 4 suites)
- [x] 实现 10% episode 子采样 (修改 dataset.py/datasets.py/finetune.py)
- [x] Smoke test 通过 (单 GPU, 3 steps)
- [x] 正式训练启动 (LIBERO-Spatial 10%, GPU 3-7, tmux session: train_baseline)

**训练配置:**
- 5x A100 80GB (GPU 3-7), batch_size=4, grad_accum=2 (等效 batch=40)
- LoRA r=32, lr=5e-4, max_steps=30005, 10x decay at 20K steps
- 10% episodes: 43/432 trajectories
- 预计训练时间: ~14 小时 (1.66s/step)
- 日志: `/root/workspace/ObjFlow_VLA/outputs/logs/train_baseline_10pct.log`
- tmux session: `train_baseline`

### 待完成

- [ ] 训练完成后评估 LIBERO-Spatial baseline
- [ ] 记录 OFT 10% baseline success rate

### Day 3 Checklist (2026-05-19)

- [x] 创建 `flow_extract` conda 环境 (tensorflow + pytorch + SAM2 + CoTracker)
- [x] 编写 RLDS → JPEG dump 脚本 (`src/data/preprocessing/dump_rlds_frames.py`)
- [x] 编写 SAM2+CoTracker flow 提取 pipeline (`src/data/preprocessing/extract_object_flow.py`)
- [x] 编写可视化脚本 (`src/analysis/visualize_flow.py`)
- [x] 编写 Go/No-Go 1 质量检查 (`src/analysis/flow_quality_check.py`)
- [x] RLDS frames dump (libero_spatial, 100 episodes)
- [x] Flow 提取完成 (100/100 episodes, GPU 0)
- [x] 可视化生成 (10 episodes, `outputs/visualizations/libero_spatial/`)
- [x] **Go/No-Go 1: GO** — 所有指标通过

**Go/No-Go 1 质量报告:**

| 指标 | 值 | 阈值 | 状态 |
|------|-----|------|------|
| Mask 成功率 | 100% | ≥70% | PASS |
| 关键点存活率 | 78.2% (std=0.059) | ≥70% | PASS |
| 终点在 mask 内 | 85.7% (std=0.051) | ≥60% | PASS |
| Mask IoU 稳定性 | 97.7% (std=0.012) | ≥80% | PASS |

- 每个 episode 检测到 5 个物体 (max_objects=5)
- 报告: `data/flow_labels/libero_spatial/quality_report.json`

- [x] SSv2 数据集下载完成 (220,847 webm, 19.4GB, via HuggingFace wget)
- [x] SSv2 数据验证通过 (10/10 视频可读, 320-428×240, 12fps)

**OFT Baseline 训练异常终止:**
- 训练跑到 step ~1507/10005 (15%) 后被 SIGKILL
- 原因: 磁盘空间不足 (98% 使用), 可能在保存 2000 step checkpoint 时触发
- 已保存 checkpoint: `outputs/runs/openvla-7b+...--2000_chkpt/`
- **需要**: 清理磁盘空间 (删除 SSv2 tar.gz archives 可释放 ~19GB) 后重启训练

**待完成:**
- [ ] 清理磁盘空间 (删除 SSv2 archives)
- [x] SSv2 100 条视频 flow 提取验证 (Go/No-Go 1 for SSv2, 阈值 ≥50%)
- [ ] 重启 OFT baseline 训练 (从 2000 step checkpoint 继续或重新开始)
- [ ] 训练完成后评估 LIBERO-Spatial baseline success rate

**SSv2 Flow 提取验证 (2026-05-19):**
- 模板筛选: 124/174 个操控相关模板, 121,659 条视频
- 验证子集: 100 条随机采样
- Flow 提取: 100/100 成功, GPU 0, 28 min
- 人手过滤: 平均 26.1 raw masks → 3.0 after filtering (88.7% 过滤掉 = 手/背景)

**Go/No-Go 1 SSv2 质量报告:**

| 指标 | 值 | 阈值 | 状态 |
|------|-----|------|------|
| Mask 成功率 | 100% | ≥50% | PASS |
| 关键点存活率 | 61.7% (std=0.215) | ≥50% | PASS |
| 终点在 mask 内 | 79.2% (std=0.121) | ≥40% | PASS |

- **DECISION: GO** — SSv2 物体 flow 质量满足要求
- 报告: `data/flow_labels/ssv2/quality_report.json`

**新增代码:**
- `src/data/preprocessing/filter_ssv2.py` — SSv2 模板筛选
- `src/data/preprocessing/preprocess_ssv2.py` — webm → JPEG 帧转换
- `src/data/preprocessing/extract_ssv2_flow.py` — SSv2 flow 提取 (含人手过滤)
- `src/analysis/flow_quality_check.py` — 更新支持 SSv2 阈值

---

## 关键命令速查

```bash
# SSH 连接
ssh Gradute-A100-8

# Claude 对话中连接
/Users/hihi/.ssh/ssh_server.sh "命令"

# 激活环境
conda activate objflow

# 带代理下载
export http_proxy=http://172.17.0.1:7890 https_proxy=http://172.17.0.1:7890

# 长任务用 tmux
tmux new-session -d -s <name> 'bash script.sh'
tmux ls          # 查看会话
tmux attach -t <name>  # 进入会话

# 查看 GPU 状态
nvidia-smi

# 查看磁盘
df -h /
```
