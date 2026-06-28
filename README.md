# FOAR: Fractal Octree AutoRegressive 3D Shape Generation

几何计算前沿 课程大作业 · 选题「3D 分形自回归模型」
小组成员：黄闰中、王宇泽、郁凯文

将 Kaiming He 等人的 **Fractal Generative Model (FGM)** 从二维图像生成扩展到三维形状生成：
一个 **权重共享的递归子生成器**（FOARNode）逐节点地把每个八叉树节点展开为其 8 个子节点，
父节点的逐子区域隐状态成为子节点的条件——即 FGM 的「模型调用模型」递归在八叉树上的对应。
与之对比的是一个我们自建的、**表示/数据/算力完全相同**的扁平多尺度自回归基线（OctGPT-lite），
唯一差别是注意力作用域（全局 vs. 递归的父→子上下文传递）。

- **P1**：无 tokenizer / 无 VAE，直接对占据建模。
- **P2**：从不序列化整棵树，每次调用注意力仅作用于 8 个子节点。

## 环境

- Python 3.10, CUDA 12.x, NVIDIA GPU (≥16 GB)。使用 [uv](https://github.com/astral-sh/uv) 管理依赖。

```bash
uv sync                      # 安装依赖（torch 2.5.1+cu124, ocnn, ...）
export PYTHONPATH=src        # 运行模块前设置
```

如需通过代理下载数据/依赖：`export HTTPS_PROXY=http://127.0.0.1:1080`。

## 数据

- **ShapeNetPart airplane**（synset `02691156`，含逐点法向，ungated）。
  来源：HuggingFace `zhangtao-whu/point_cloud_datasets` →
  `pcm/ShapeNetPart/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip`（707 MB）。
- 解压 airplane 子集 + split 至 `data/raw/...`，划分 train/val/test = 1958/391/341。

```bash
uv run python scripts/download_data.py      # 下载并解压 airplane 子集
uv run python scripts/prepare_data.py       # 预处理为归一化 .npy 点云缓存
uv run python scripts/build_reference.py --split val  --depth 6
uv run python scripts/build_reference.py --split test --depth 6
```

## 训练

```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m foar.train --config configs/foar_d6.yaml   # FOAR
CUDA_VISIBLE_DEVICES=1 uv run python -m foar.train --config configs/flat_d6.yaml   # 扁平基线
# 命令行覆盖：--set epochs=400 batch_size=16 ...
```

## 采样与评测

```bash
uv run python -m foar.sample --ckpt experiments/foar_d6/ckpt.pt --n 391 \
    --out experiments/foar_d6 --temperature 1.0
uv run python scripts/evaluate.py --gen experiments/foar_d6/samples.npz \
    --ref data/cache/ref_d6_val.npz --name foar_d6
```

指标：1-NNA-CD（主，理想 50%）、MMD-CD、COV-CD、JSD（PointFlow/OctGPT 体系，GPU 实现）。

## 消融与效率

```bash
for c in foar_noglobal foar_noguide foar_neighbors foar_noshare foar_local; do
  uv run python -m foar.train --config configs/ablations/$c.yaml
done
uv run python scripts/benchmark_efficiency.py     # FOAR vs Flat 显存/时延 @ 深度 5/6/7
uv run python scripts/collect_results.py          # 汇总成表
```

一键复现：`bash scripts/run_all.sh`

## 代码结构

```
src/foar/
  data/shapenetpart.py     数据加载与归一化
  data/octree_dataset.py   八叉树数据集 + collate
  octree_utils.py          占据目标、父→子上下文 scatter、点云/网格导出
  models/blocks.py         Transformer 块、3D 位置编码、八分体偏移
  models/flat_baseline.py  扁平多尺度自回归（OctGPT-lite）
  models/foar.py           FOAR（FOARNode + 递归）
  train.py / sample.py / eval_metrics.py / config.py
configs/                   flat_d6 / foar_d6 / ablations/*
scripts/                   数据/参考/评测/效率/汇总
tests/                     单元测试（八叉树不变量、上下文对齐、模型、指标）
report/report.tex          实验报告（LaTeX，Overleaf 编译）
```

## 测试

```bash
uv run python -m pytest tests/ -q
```

关键正确性门：八叉树占据 roundtrip、父→子上下文 scatter 对齐（FOAR 递归核心）、
八分体偏移与 ocnn 一致、过拟合 4 形状（`scripts/overfit.py`）。

## 主要结果（ShapeNet airplane, val, best-temp）

| 深度 | 模型 | 1-NNA↓(→50) | COV↑ | MMD↓(×10³) | JSD↓ |
|---|---|---|---|---|---|
| D=6 | Flat-AR (baseline) | 98.3 | 11.3 | 6.44 | 22.7 |
| D=6 | Basic FOAR | 100.0 | 2.3 | 22.1 | 48.1 |
| D=6 | **Hybrid FOAR (ours)** | 99.1 | 10.2 | 6.90 | 21.5 |

诚实的科学结论链：**基本 FOAR 显著逊于扁平基线**（COV 2–4% vs 11–13%）→ 消融表明
全局/引导/邻居/粗网格条件均无法修复，根因是**粗层节点缺乏协调**（机翼无法形成）→
提出 **Hybrid FOAR**（粗层廉价跨节点注意力 + 细层高效递归）**恢复到扁平水平质量**。
效率上，加梯度检查点后 FOAR 在 depth-7 显存减半（4.2 vs 7.8GB）、可处理 ~2× 更长序列。

## 进一步探索（Round 2）

- **方向 A — 无 tokenizer 的逐叶几何**：为每个最细叶预测法向+有符号位移（ocnn `ND`，无 VAE）
  → 亚体素定向点 → 表面 Chamfer 锐化 ~16%（Flat）/ ~8%（FOAR）。可 screened-Poisson 成网格。
  ```bash
  uv run python -m foar.train --config configs/geo/flat_d6_geo.yaml   # 热启动微调几何头
  uv run python scripts/eval_geo.py --ckpt experiments/flat_d6_geo/ckpt.pt --K 6
  ```
- **方向 B — 粗到细超分辨率**：给定真实粗八叉树（深度 <K），递归合成细层（零样本）。
  K-sweep 定量证实诊断：FOAR-local 误差随 K 增大从 ~30 坍缩到 ~3（粗条件替代缺失的全局协调）。
  ```bash
  uv run python scripts/eval_sr.py --ckpt experiments/foar_hybrid/ckpt.pt --Ks 2 3 4 5
  ```
- 平滑网格需要 open3d + libGL：`LD_LIBRARY_PATH=$PWD/.liblink:...`（`.liblink/` 内为暂存的 GL 库）。

## 交付物

- **代码**：本仓库（`src/`、`scripts/`、`configs/`、`tests/`）。
- **报告**：`report/report.tex`（中文 LaTeX，Overleaf 编译；图在 `report/figures/`）。
- **数据**：ShapeNetPart airplane（`scripts/download_data.py` 自动下载，见上）。
- **模型参数**：`experiments/<name>/ckpt.pt`（每个 ~25MB，共 ~350MB）。体积较大，建议
  上传北大网盘后提供下载链接；`train.log` 已随仓库保留作为训练记录。
- **研究材料**：`research/`（FGM/OctGPT/O-CNN 代码阅读笔记 + 3 份综述 + `RESEARCH_SYNTHESIS.md`），
  `docs/superpowers/`（设计文档与实现计划）。

## 集群训练（可选）

辅助实验（depth-5、消融、Hybrid）通过 SenseCore ACP 在 H100 上并行训练
（`scripts/acp/`）；本地 2×4090 亦可完整复现（见上「训练」）。
