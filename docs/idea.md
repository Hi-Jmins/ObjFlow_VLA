# ObjFlow-VLA: Where to Track Matters

**核心主张**: Trajectory-based robot learning 中，追踪点的选择位置至关重要。现有方法 (ATM, Im2Flow2Act, LILAC) 均使用 uniform grid/bbox 内均匀采样，大量点浪费在背景或非关键区域。我们证明 **object-centric point selection** (SAM2 instance segmentation + FPS within masks) 在多个层面优于 uniform grid。

---

## 一、研究定位

### 1.1 Background

**ATM** (RSS 2024): 首次证明 2D point trajectory 是有效的 policy learning 表征。均匀网格 32 点 + CoTracker 追踪。仅在 LIBERO in-domain robot demo 上预训练 Track Transformer。

**Im2Flow2Act** (CoRL 2024): 证明 object flow 是跨域不变的操控接口。GroundingDINO bbox + TAPIR 追踪 1024 点（bbox 内均匀采样）。小规模 task-specific 人类 demo，自定义 benchmark。

**LILAC** (RA-L 2026): Language-conditioned VLA 直接预测 object-centric optical flow。Qwen-2.5-VL bbox + CoTracker3 追踪（bbox 内均匀采样）。Fractal + BridgeV2 数据，自建 benchmark。

**Tra-MoE** (CVPR 2025): ATM 的 MoE scale-up，改架构不改采样策略。正交互补。

**PPI** (RSS 2025): Object pointflow for bimanual manipulation。验证物体级点追踪有效。

### 1.2 Gap

所有现有工作都使用 **uniform grid 或 bbox 内均匀采样**，没人研究过：
1. **点选择策略本身对性能的影响** — 没有 uniform vs object-centric 的直接消融
2. **Instance segmentation + FPS** 作为采样策略 — 现有方法最多用 bbox，不用精确 mask
3. **大规模通用人类视频 (SSv2) 的 object-centric 利用** — Im2Flow2Act/LILAC 都只用小规模 task-specific 人类 demo

### 1.3 Our Contribution

1. **Point selection ablation (Phase C)**: 同架构 (ATM) 只改点选择 → OC-ATM vs ATM，最 clean 的消融，证明 "where to track matters"
2. **VLA integration (Phase B)**: Object-centric flow 作为 VLA auxiliary loss → ObjFlow-VLA vs PointFlow-VLA
3. **Cross-domain transfer (Phase A, 远期)**: SSv2 大规模人类视频 + object-centric tracking → 证明 uniform sampling 追踪人手/背景是跨域噪声源

### 1.4 与现有工作的区分

| 维度 | Im2Flow2Act | LILAC | ATM | **Ours** |
|------|-------------|-------|-----|----------|
| Flow 作用 | Policy 输入 | Primary output | TT 表征 | **Auxiliary loss** |
| 采样策略 | bbox 内均匀 1024pt | bbox 内均匀 | 全图均匀 98+1000pt | **SAM2 mask 内 FPS** |
| 人类视频 | 小规模 task-specific | 小规模 task-specific | 无 | **SSv2 大规模通用** |
| Backbone | 自定义小模型 | 自定义小模型 | 独立 TT+Policy | **OpenVLA-OFT 7B VLA** |
| Benchmark | 4 自定义任务 | 自建 + 5 真机 | LIBERO (full data) | **LIBERO 低数据 regime** |
| 点选择消融 | 无 | 无 | 无 | **核心贡献** |

---

## 二、渐进式验证路径

```
Phase C (当前): OC-ATM vs ATM
  → 同架构、同训练、只改点选择 → 最 clean 的消融
  → 如果 OC-ATM > ATM → "where to track matters" 成立

Phase B (C 成功后): ObjFlow-VLA vs PointFlow-VLA
  → 同 VLA backbone, 同训练策略, 只改 flow 类型
  → 验证 object-centric flow 在 VLA 中的优势

Phase A (远期可选): + SSv2 scale-up
  → ObjFlow-VLA+SSv2 vs ATM+SSv2 → money result
  → 需自建 ATM+SSv2 baseline (~24h)
```

---

## 三、Phase C 详细设计: OC-ATM

### 3.1 核心思路

ATM 原版 pipeline:
```
video → uniform grid 98pt + random 1000pt → CoTracker 追踪 → 1098 tracks
  → Track Transformer 训练时随机采样 32pt → predict future tracks → Policy
```

OC-ATM pipeline (**只改预处理**):
```
video → SAM2 分割物体 mask → mask 内随机采样 1000pt + mask 内 grid 98pt → CoTracker 追踪 → 1098 tracks
  → Track Transformer 训练时随机采样 32pt → predict future tracks → Policy
           ↑ 这里不变                                              ↑ 这里不变
```

**唯一改动**: `preprocess_libero.py` 中的 `track_through_video()` 函数。

### 3.2 ATM 原版数据格式

预处理后的 demo HDF5:
```
root/
  actions: (T, 7) float64
  agentview/
    video: (1, T, 3, 128, 128) uint8
    tracks: (1, T, 1098, 2) float32  ← 归一化到 [0,1]
    vis: (1, T, 1098) bool
  eye_in_hand/
    video: (1, T, 3, 128, 128) uint8
    tracks: (1, T, 1098, 2) float32
    vis: (1, T, 1098) bool
  extra_states/...
  task_emb_bert: (768,) float32
```

Track Transformer 配置:
- `num_track_ids=32`: 训练时从 1098 中随机采样 32 个
- `num_track_ts=16`: 16 步时间窗口
- `sample_tracks_visible_first()`: 优先采样初始帧可见的点

### 3.3 OC-ATM 改动点

**只改 `track_through_video()`**:
```python
# ATM 原版
def track_through_video(video, track_model, num_points=1000):
    points = sample_from_mask(全图 mask, 1000)       # 全图随机 1000 点
    grid_points = sample_double_grid(7) * H           # 均匀网格 98 点
    tracks = cotracker(video, points + grid_points)    # → 1098 tracks

# OC-ATM
def track_through_video_oc(video, track_model, sam2_predictor, num_points=1000):
    masks = sam2_segment(video[0], sam2_predictor)     # SAM2 分割第一帧
    masks = filter_masks(masks)                        # 过滤太大/太小的 mask
    oc_points = sample_from_masks(masks, 1000)         # mask 内随机 1000 点
    oc_grid = sample_grid_in_masks(masks, ~98)         # mask 内网格 ~98 点
    tracks = cotracker(video, oc_points + oc_grid)     # → ~1098 tracks
```

### 3.4 SAM2 分割策略 (LIBERO)

LIBERO 是仿真环境，图像清晰，SAM2 auto mode 效果好。

分割流程:
1. 取第一帧 RGB (128×128)
2. SAM2 automatic mask generation
3. 过滤规则:
   - 面积 < 1% 图像 → 去掉 (太小的碎片)
   - 面积 > 50% 图像 → 去掉 (背景/桌面)
   - 保留 top-K 个物体 (K=5-8)
4. 可选: 保留机械臂 mask (作为消融)

### 3.5 点分配策略

```python
def allocate_points_to_masks(masks, total_points=1000):
    """按 mask 面积比例分配点数，每个 mask 至少 min_points 个"""
    areas = [mask.sum() for mask in masks]
    total_area = sum(areas)
    points_per_mask = []
    for area in areas:
        n = max(int(total_points * area / total_area), 50)  # 每 mask 至少 50 点
        points_per_mask.append(n)
    # 调整总数到 total_points
    ...
    return points_per_mask
```

### 3.6 实验矩阵

| 方法 | 点采样 | 数据 | 状态 |
|------|--------|------|------|
| ATM 原版 | 均匀 98+1000pt | LIBERO-Spatial 10% | ✅ 已完成 (best 77.5%) |
| **OC-ATM** | **SAM2 mask 内 ~1098pt** | LIBERO-Spatial 10% | **待做** |

### 3.7 Go/No-Go 判定

| 结果 | 判定 | 下一步 |
|------|------|--------|
| OC-ATM > ATM + 5% | **Strong Go** | Phase B |
| OC-ATM > ATM + 2% | **Go** | Phase B + 多 seed |
| OC-ATM ≈ ATM (±2%) | **Weak** | 分析原因 |
| OC-ATM < ATM | **No-Go** | Pivot |

---

## 四、Phase B 设计 (Phase C Go 后)

### VLA + Object-Centric Flow Auxiliary Loss

```
OpenVLA-OFT backbone
  + flow head (预测 object-centric flow)
  + action head (预测 robot action)
  loss = L_action + λ * L_flow

对比:
  ObjFlow-VLA (物体内 FPS flow) vs PointFlow-VLA (均匀网格 flow)
  → 同 backbone, 同训练, 只改 flow 标签类型
```

---

## 五、Phase A 设计 (远期，Phase B Go 后)

### SSv2 跨域 Scale-up

```
ObjFlow-VLA + SSv2 预训练 (object-centric flow from SSv2)
  vs
ATM + SSv2 预训练 (uniform grid flow from SSv2, 需自建)

核心 claim: 同样的人类视频数据 (SSv2)，object-centric 追踪
利用效率远高于 uniform grid (因为后者追踪到人手/背景噪声)
```

---

## 六、Baseline 体系

| # | Phase | 方法 | 点采样 | 状态 |
|---|-------|------|--------|------|
| 1 | C | ATM 原版 | 均匀 grid+random | ✅ 完成 |
| 2 | C | **OC-ATM** | SAM2 mask 内 | **当前** |
| 3 | B | OpenVLA-OFT | — | ✅ 完成 |
| 4 | B | PointFlow-VLA | 均匀 flow auxiliary | 待做 |
| 5 | B | **ObjFlow-VLA** | 物体 flow auxiliary | 待做 |
| 6 | A | ATM+SSv2 | 均匀+SSv2 pretrain | 远期 |
| 7 | A | ObjFlow-VLA+SSv2 | 物体+SSv2 pretrain | 远期 |

---

## 七、论文叙事

> "ATM (RSS 2024) demonstrated that 2D point trajectories enable effective policy learning. Im2Flow2Act (CoRL 2024) showed that object-level flow bridges the human-robot domain gap. However, a fundamental question remains unexamined: **does the point selection strategy matter for trajectory-based policy learning?** All existing methods sample tracking points uniformly — via image-wide grids (ATM) or within bounding boxes (Im2Flow2Act, LILAC). We show that this uniform sampling is suboptimal: many tracked points land on static backgrounds, task-irrelevant regions, or (in human videos) embodiment-specific features like hands. We propose **object-centric point selection** via instance segmentation (SAM2) and farthest-point sampling within object masks. Through controlled ablations on ATM (Phase C: OC-ATM) and integration as VLA auxiliary loss (Phase B: ObjFlow-VLA), we demonstrate consistent improvements in low-data regimes on LIBERO, establishing that **where you track matters as much as how you track**."

---

## 八、时间线

| 周 | 任务 | 产出 |
|----|------|------|
| W1 | ✅ 环境 + OFT/ATM baseline | Baseline 数字 |
| **W2** | **Phase C: OC-ATM** | OC-ATM vs ATM 对比 → Go/No-Go |
| W3 | Phase B: PointFlow-VLA + ObjFlow-VLA | VLA 集成对比 |
| W4 | 多 seed + 更多 tasks | 稳健性验证 |
| W5-6 | 消融实验 | 点数量、采样策略、mask 质量 |
| W7-8 | (可选) Phase A: SSv2 | 跨域 money result |
| W9-12 | 论文写作 | 投稿 |

---

## 九、Pivot 策略

| 结果 | 论文方向 |
|------|---------|
| OC-ATM > ATM, ObjFlow > PointFlow | **"Where to Track Matters"** — 完整 story |
| OC-ATM > ATM, ObjFlow ≈ PointFlow | **"Object-Centric Point Selection for Trajectory Learning"** — 聚焦 ATM 改进 |
| OC-ATM ≈ ATM, ObjFlow > PointFlow | **"Object-Centric Flow as VLA Auxiliary"** — VLA 协同效应 |
| 都不行 | 分析原因 → Pivot 到 progressive training |

---

## 十、关键注意事项

1. OC-ATM 与 ATM 总点数对齐 (~1098)，训练时同样随机采样 32 点
2. Phase C 只改预处理脚本，不改 Track Transformer 和 Policy 架构
3. SAM2 在 LIBERO 仿真图像上分割质量高 (已验证)
4. 是否将机械臂视为"物体"参与采样 → 作为消融实验
5. 10% 数据 regime 方差大 → 需多 seed 确认
6. ATM 原版只预处理了 4/10 tasks → OC-ATM 先做同样 4 tasks 对齐
