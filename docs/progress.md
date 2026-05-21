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
- [x] 跑通 LIBERO 评估 (2k checkpoint smoke test, 确认环境正确)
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
- 训练跑到 step 2000/10005 (20%) 后在保存 checkpoint 时被 SIGKILL
- 原因: 磁盘空间不足 (98% 使用), 保存 checkpoint (~15GB) 时磁盘耗尽触发 OOM killer
- 2000 step checkpoint 完整保存: `outputs/runs/openvla-7b+...--2000_chkpt/`
- **已恢复**: 使用 `--resume True --resume_step 2000` 从 checkpoint 继续训练

**LIBERO 评估环境验证 (2026-05-19):**
- 使用 2000 step checkpoint 进行 smoke test
- LoRA merge 完成: `merge_lora_weights_and_save.py` (base: openvla-7b, 67s)
- LIBERO config 配置: `~/.libero/config.yaml` (数据集路径 → `/root/workspace/ObjFlow_VLA/data/libero/`)
- 环境依赖: `MUJOCO_GL=egl`, `conda activate openvla-oft`
- Eval 脚本: `third_party/openvla-oft/experiments/robot/libero/run_libero_eval.py`
- 验证结果: **PASS** — 模型加载、MuJoCo 渲染、推理、视频保存全部正常
- 每 episode 耗时: ~95s (single GPU)
- tmux session: `eval_smoke` (10 tasks × 3 trials, 运行中)
- 日志: `outputs/logs/eval_smoke_test/`

**待完成:**
- [x] SSv2 100 条视频 flow 提取验证 (Go/No-Go 1 for SSv2, 阈值 ≥50%)
- [x] LIBERO 评估环境验证通过 (2k checkpoint smoke test)
- [x] 重启 OFT baseline 训练 (从 2000 step checkpoint 继续, GPU 4-7, tmux: train_baseline)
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

**OFT Baseline 训练恢复 (2026-05-19 晚):**
- 训练实际跑到 step 2000/10005 后在保存 checkpoint 时被 SIGKILL (磁盘满)
- 2000 step checkpoint 完整保存: `outputs/runs/...-baseline_10pct_spatial--2000_chkpt/`
- 使用 `--resume True --resume_step 2000` 从 checkpoint 恢复
- GPU 4-7 (4x A100), ~2.75s/step, 剩余 8005 steps ≈ 6.1h
- tmux session: `train_baseline`
- 日志: `outputs/logs/resume_baseline_10pct.log`

### Phase 2a: ATM 原版 Baseline (2026-05-19 晚)

- [x] 创建 `atm` conda 环境 (Python 3.8, PyTorch 2.4.1+cu121)
- [x] 安装 robosuite + robomimic (git submodule)
- [x] 下载 ATM released checkpoints (Track Transformer, 310MB)
  - `third_party/ATM/results/track_transformer/libero_track_transformer_libero-spatial/`
- [x] 下载 CoTracker v2 模型 (195MB, `/root/.cache/torch/hub/checkpoints/cotracker2.pth`)
- [ ] LIBERO-Spatial 数据预处理 (CoTracker 追踪, ~9.5h, GPU 3)
- [ ] 数据 split (生成 bc_train_5 = 10%)
- [ ] 修改 ATM 训练脚本 (NUM_DEMOS=5)
- [ ] ATM policy 训练 (GPU 3-7)
- [ ] ATM 评估

**ATM 预处理进度:**
- tmux session: `atm_preprocess`
- 日志: `outputs/logs/atm_preprocess.log`
- 速度: ~68s/demo, 10 tasks × 50 demos = 500 demos ≈ 9.5h
- 预处理内容: CoTracker v2 追踪 1000 pts + BERT task embedding
- 输出: `third_party/ATM/data/atm_libero/libero_spatial/`

**ATM Conda 环境:**
```
环境名: atm
Python: 3.8
激活: conda activate atm
关键包: torch 2.4.1+cu121, transformers 4.46.3, hydra-core 1.3.2,
        deepspeed, lightning, robosuite, robomimic
注意: environment.yml 不包含所有依赖, 需手动安装:
      click, natsort, easydict, einops, flow-vis, hydra-core,
      transformers, moviepy, mediapy, cmake
```

**已知数据一致性问题 (待后续解决):**

> OFT 用 RLDS no-noops 数据训练, ATM 用原始 HDF5 (含 no-ops)。
> - No-ops 差异: RLDS 版本移除了 no-op timesteps, HDF5 包含全部 timesteps
> - 10% episode 选择不对齐: OFT 用 `shuffle(10000).take(5)` 随机, ATM 用 `natsorted[:5]` 确定性前 5 个
> - 图像格式: RLDS 中可能经 JPEG 压缩, HDF5 为 raw uint8
>
> **当前策略**: 先用各自默认 pipeline 跑通验证, 后续统一:
> 1. 从原始 HDF5 过滤 no-ops → 喂给 ATM (无精度损失)
> 2. 固定 episode split seed → 两边用同一批 demos
> 3. 公平对比时重新训练

**2K checkpoint 评估结果 (2026-05-19):**
- eval_smoke 完成: 10 tasks × 3 trials = 30 episodes, **0% success rate**
- 预期中 — 仅训练 2000 步 (20%), 模型未收敛
- 评估 pipeline 验证通过: 模型加载、MuJoCo 渲染、推理、视频保存全部正常

**ATM 环境搭建踩坑记录:**
- `environment.yml` 创建环境后缺大量依赖, 需手动安装:
  - cmake (egl_probe 编译需要)
  - click, natsort, easydict, einops, flow-vis, hydra-core
  - transformers, moviepy, mediapy
- CoTracker v2 模型 (195MB) 自动下载极慢 (HuggingFace 直连), 需手动走代理下载到 `~/.cache/torch/hub/checkpoints/cotracker2.pth`
- ATM 的 `data/` 目录需手动 `mkdir -p` 后才能 symlink

**自动化 pipeline (2026-05-19 16:27 启动):**

当前并行运行:

| tmux session | 任务 | GPU | 进度 (启动时) |
|---|---|---|---|
| `train_baseline` | OFT resume 训练 (step 2000→10005) | 4-7 | step 3178/10005 (32%) |
| `atm_preprocess` | ATM 数据预处理 (CoTracker) | 3 | task 1, 7/50 demos |
| `watchdog` | 自动监控+衔接 | — | 每 5 min 检查 |

自动衔接流程:
```
watchdog 监控:
  OFT 训练完成 → 自动启动 OFT 评估 (tmux:eval_oft, GPU 3, 10 trials/task)
  OFT 评估完成 + ATM 预处理完成 → 自动启动 ATM policy 训练 (tmux:atm_train, GPU 3-7)
```

预计时间线:
- OFT 训练完成: ~2026-05-19 22:00 (6.1h)
- OFT 评估完成: ~2026-05-19 24:00 (约 2h, 10 tasks × 10 trials)
- ATM 预处理完成: ~2026-05-20 02:00 (9.5h)
- ATM policy 训练: ~2026-05-20 02:00 开始, ~8h → ~2026-05-20 10:00 完成

**新增脚本:**
- `scripts/resume_baseline_10pct.sh` — OFT 恢复训练 (GPU 4-7, resume from 2000)
- `scripts/eval_oft_final.sh` — OFT 最终评估 (GPU 3, 10 trials/task)
- `scripts/train_atm_policy.py` + `train_atm_policy.sh` — ATM 10% policy 训练 (GPU 3-7, NUM_DEMOS=5)
- `scripts/atm_preprocess.sh` — ATM 数据预处理
- `scripts/watchdog.sh` — 自动监控+衔接

### 待完成 (自动执行中)

- [ ] OFT 训练完成 → 记录最终 loss
- [ ] OFT 评估 → 记录 LIBERO-Spatial 10% success rate (OFT baseline 数字)
- [x] ATM 预处理完成 (2026-05-19 20:56)
- [ ] ATM policy 训练完成 → 评估 ATM baseline success rate
- [ ] 对比 OFT vs ATM baseline 数字

### Day 4 修复 (2026-05-20)

Watchdog 在 5/19 20:56 正常退出，但触发的后续任务全部失败，服务器空转。

**问题诊断与修复:**

| 问题 | 根因 | 修复 |
|------|------|------|
| OFT 训练反复在 save checkpoint 时 SIGKILL | `merge_lora_during_training=True` 在 save 时加载完整 7B base model 做 LoRA merge，导致 OOM | 加 `--merge_lora_during_training False`，训练时只保存 LoRA adapter，最后离线 merge |
| OFT 4000_chkpt/6000_chkpt 缺 config.json 和 model safetensors | checkpoint 只保存增量文件 | 从 2000_chkpt 复制 config.json + symlink safetensors |
| OFT eval `--pretrained_checkpoint` 缺参数 | 脚本 typo | 修复为 `--pretrained_checkpoint $CKPT_DIR` |
| ATM atm env 缺 lightning/wandb/timm/bddl/cloudpickle/gym/natsort | `environment.yml` 不完整 | 逐一 `pip install` |
| ATM robosuite 强制 `MUJOCO_GL=egl` 覆盖环境变量 | `binding_utils.py` 第 43 行 | patch: `elif "MUJOCO_GL" not in os.environ` |
| ATM deepspeed 不可用 (Python 3.8 编译失败) | 依赖缺失 | 改用 `DDPStrategy(find_unused_parameters=True)` |
| ATM wandb 无 API key crash | 未配置 wandb | 添加 `WANDB_MODE=disabled` + `dry=true` |
| ATM 数据缺 bc_train_5/val 子目录 | 预处理后未运行 data split | 运行 `scripts/split_libero_dataset.py` |
| ATM forward_loss/forward_vis 不兼容 lightning 2.3.3 | 新版 Fabric 要求显式标记 forward method | 添加 `model.mark_forward_method("forward_loss")` 和 `"forward_vis"` |
| ATM cache_image=true 导致 GPU OOM | 默认 batch_size=128 + 全量缓存 | 降为 batch_size=32, cache_image=false |

**当前运行状态 (2026-05-20 06:15):**

| tmux session | 任务 | GPU | 进度 |
|---|---|---|---|
| `train_baseline` | OFT resume 训练 (step 6000→10005) | 3,4,5 | step ~6500/10005 |
| `atm_train` | ATM policy 训练 (101 epochs) | 6 | epoch 1/101, loss 0.086 |
| `watchdog` | 监控 OFT → 自动启动 eval | — | 运行中 |

**OFT 训练历程:**
- 原始训练 (5 GPU): step 0→2000, SIGKILL at save
- Resume 1 (4 GPU): step 2000→4000, SIGKILL at save
- Resume 2 (3 GPU): step 4000→6000, SIGKILL at save (同一 merge_lora 问题)
- **Resume 3 (3 GPU, merge_lora=False)**: step 6000→10005, 运行中 ✅

**修改的文件:**
- `scripts/eval_oft_final.sh` — 修复 checkpoint 参数
- `scripts/resume_baseline_from6k.sh` — 新增，从 6000 resume + merge_lora=False
- `scripts/train_atm_policy.py` — GPU 改为 [0], 加 dry=true, batch_size=32
- `scripts/train_atm_policy_v3.sh` — 新增，MUJOCO_GL=disable, WANDB_MODE=disabled, 单 GPU
- `scripts/watchdog_v2.sh` — 新增，监控 OFT 训练 → 自动启动 eval
- `third_party/ATM/engine/train_bc.py` — strategy 改 DDPStrategy, 加 mark_forward_method
- `third_party/ATM/third_party/robosuite/robosuite/utils/binding_utils.py` — 不覆盖 MUJOCO_GL

**ATM Conda 环境额外安装的包:**
```
pip install lightning wandb timm bddl cloudpickle gym natsort
```

### Day 4-5 训练完成 & Eval 环境搭建 (2026-05-20 ~ 05-21)

**OFT Baseline 训练完成 ✅ (2026-05-20 08:33)**
- 训练 step 6000→10005, 用时 ~2.5h (GPU 3/4/5)
- `merge_lora_during_training=False` 成功避免 OOM
- 最终 loss: ~0.09-0.12
- Checkpoint: `outputs/runs/...-baseline_10pct_spatial--10000_chkpt/`
- 10000_chkpt 补全: 从 2000_chkpt 复制 config.json + symlink safetensors

**ATM Baseline 训练完成 ✅ (2026-05-20 07:49)**
- 101 epochs, 用时 1h37m (GPU 6)
- Best epoch: 15, Best val loss: 0.0436
- Final train loss: 0.006, Final val loss: 0.050 (有过拟合)
- Checkpoint: `third_party/ATM/results/policy/0520_atm-policy_libero-spatial_demo5_10pct_0612_seed0/`

**ATM Eval 完成 ✅ (2026-05-20)**

新建 `libero_eval` conda 环境 (Python 3.10, mujoco 3.8.1 支持 EGL):
```
环境名: libero_eval
Python: 3.10
激活: conda activate libero_eval
关键包: torch 2.2.0+cu121, mujoco 3.8.1, lightning, robosuite (vendored),
        robomimic, numba, moviepy<2, opencv-python-headless
用途: ATM/OFT 在 LIBERO 仿真中的 rollout 评估
```

搭建过程中解决的问题:
- atm env (Python 3.8) 的 mujoco 3.2.3 不支持 EGL → 新建 Python 3.10 env
- numpy 2.x 与 torch 2.2 不兼容 → 降级 numpy<2
- moviepy 2.x API 变更 (`moviepy.editor` 移除) → 安装 moviepy<2
- robosuite EGL device 检查与 CUDA_VISIBLE_DEVICES 冲突 → 不设 CUDA_VISIBLE_DEVICES, 用 train_gpus 参数指定 GPU
- Lightning `mark_forward_method("act")` → 在 eval_mv_bc.py 中添加
- `~/.libero/config.yaml` 缺少 `task_embeddings` 路径 → 添加

**ATM Eval 结果 (LIBERO-Spatial 10%, 4/10 tasks, 20 rollouts/task):**

| Checkpoint | env0 | env1 | env2 | env3 | **avg** |
|------------|------|------|------|------|---------|
| best (ep15) | 100% | 0% | 80% | 100% | **70.0%** |
| ep80 | 90% | 75% | 45% | 100% | **77.5%** |
| ep90 | 80% | 60% | 45% | 95% | **70.0%** |
| final (ep100) | 90% | 70% | 35% | 95% | **72.5%** |

⚠️ 注意:
- 仅评估了预处理过的 4/10 tasks (env0-3)
- 每 task 仅 20 rollouts (vec_env_num=10, 2 轮), 方差较大
- env1 在 best ckpt 为 0% 但 ep80 为 75%, 说明方差大

**OFT Eval 进行中 🔄 (2026-05-21)**
- GPU 7, `conda activate openvla-oft`, `MUJOCO_GL=egl`
- 修复 EGL device 问题: patch robosuite egl_context.py fallback to device 0
- tmux session: `eval_oft`
- 10 tasks × 10 trials = 100 rollouts
- 第 1 个 task episode 1 成功

**修改的文件:**
- `third_party/ATM/scripts/eval_libero_policy.py` — train_gpu_ids/env_gpu_ids 适配
- `third_party/ATM/engine/eval_mv_bc.py` — 添加 `model.mark_forward_method("act")`
- `~/.libero/config.yaml` — 添加 task_embeddings 路径
- `scripts/eval_oft_final.sh` — CUDA_VISIBLE_DEVICES=7, MUJOCO_GL=egl
- `openvla-oft robosuite egl_context.py` — fallback device_idx=0 when out of range

### 研究方向重要修正 (2026-05-21)

**ATM 事实修正:**
- ATM 原版 **未使用 SSv2 预训练** — Track Transformer 仅在 LIBERO in-domain robot demo 上训练
- ATM 跨域实验仅用 100 条手工采集人类视频 (非 SSv2), 3 个真实任务
- ATM 用 32 点均匀网格 (非 idea.md 中写的 64 点)
- idea.md 中 "ATM+SSv2 released checkpoint" 不存在, 需自行实现

**实验策略调整为渐进式验证:**
```
Phase C (当前): OC-ATM vs ATM → 最小改动验证 object-centric 点选择
Phase B (C成功后): ObjFlow-VLA vs PointFlow-VLA → VLA 集成
Phase A (远期可选): +SSv2 → money result (需自建 ATM+SSv2 baseline)
```

**idea.md 已全面更新** — 修正 ATM 描述, 新增 Phase C 完整设计 (~200行), 更新 baseline 体系/timeline/pivot 策略

### 当前状态 (2026-05-21)

| 任务 | 状态 | 结果 |
|------|------|------|
| OFT 训练 | ✅ 完成 | step 10005, loss ~0.10 |
| ATM 训练 (4 tasks) | ✅ 完成 | 101 epochs, best@ep15 |
| ATM eval (4 tasks) | ✅ 完成 | best 70%, ep80 77.5%, final 72.5% |
| OFT eval | 🔄 运行中 | GPU 7, 10 tasks × 10 trials |
| **Phase C: OC-ATM** | 🔄 **进行中** | 见下方详情 |

### Phase C: OC-ATM 完整公平对比 (2026-05-21 ~ 05-22)

**文献调研结论 (2026-05-21)**:
- Im2Flow2Act (CoRL 2024): object flow 跨域不变 — 已证明概念，但用 bbox 内均匀采样, 小规模 task-specific demo
- LILAC (RA-L 2026): object-centric flow + VLA — 但用 bbox 内均匀采样, 自建 benchmark
- **没人做过**: uniform vs object-centric point selection 的直接消融
- **我们的 framing**: "Where to Track Matters" — point selection strategy 是被忽视的关键变量

**idea.md 重写** — 新 framing, 文献定位, Phase C/B/A 渐进验证路径

**预处理进行中 (并行)**:

| tmux session | 任务 | GPU | 预计完成 |
|---|---|---|---|
| `atm_preprocess` | ATM 原版补全 6/10 tasks (全 10 tasks × 50 demos) | 4 | ~22:00 (5.3h) |
| `oc_preprocess` | OC-ATM 全 10 tasks × 50 demos (SAM2 + CoTracker) | 3 | ~01:00 (8.6h) |
| `watchdog` | 监控预处理 → 自动启动后续 pipeline | — | 自动 |

**OC-ATM 预处理改动**: 只改 `track_through_video()` 中的点采样策略
- ATM: `sample_from_mask(全图, 1000)` + `sample_double_grid(7)` = 1098 均匀点
- OC-ATM: `sample_from_masks(SAM2 object masks, 1000)` + `sample_grid_in_masks(masks, ~98)` ≈ 1098 物体内点
- 其他完全一致: CoTracker2 追踪, HDF5 格式, 归一化

**自动 pipeline (watchdog 触发)**:
```
预处理完成 → split_libero_dataset.py (train/val/bc_train_5)
  → Track Transformer 训练 (1001 epochs, 全部 50 demos)
  → Policy 训练 (101 epochs, bc_train_5 = 10% = 5 demos/task)
  → Eval (10 tasks × 20 rollouts/task)
```

**新增脚本**:
- `scripts/preprocess_libero_oc.py` — OC-ATM 预处理 (SAM2 分割 + mask 内采样 + CoTracker)
- `scripts/phase_c_pipeline.sh` — 通用 pipeline (split → TT → Policy → Eval)
- `scripts/watchdog_phase_c.sh` — 监控预处理完成后自动触发 pipeline

**修复**:
- ATM `preprocess_libero.py`: 添加 `.hdf5` 过滤 + 排序
- BERT task embedding cache: 重新生成 10 tasks (之前只有 4 tasks)
- `flow_extract` env: 安装 transformers<5, flow-vis, moviepy<2, natsort, easydict, click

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
