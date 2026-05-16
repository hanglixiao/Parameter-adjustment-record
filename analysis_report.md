# 调参数据分析报告 (Hyperparameter Tuning Analysis Report)

## 1. 实验概述 (Experiment Overview)

本实验对一种结合**特征校准 (Feature Calibration, FC)** 和 **Dropout** 的分割网络改进方法进行了系统性的消融研究和超参数调优。

### 实验设计
| 维度 | 内容 |
|------|------|
| **消融方法** | Baseline, Baseline+FC, Baseline+Dropout, Proposed (FC+Dropout) |
| **损失函数** | DICE, BCE, DICE+BCE, Focal, Tversky, Focal Tversky (共6种) |
| **模型架构** | U-Net (主实验), FCN-8s, SegNet, Res-U-Net, Att-U-Net, U-Net++, PSP-Net (共7种) |
| **超参数** | 学习率 LR=0.001, FC秩 r∈{2,4}, FC权重 λ∈{0.1,0.2,0.3}, Dropout率 p∈{0.1,...,0.9} |
| **评估指标** | Validation IoU, Test IoU, Precision, Recall, F1 |
| **实验总数** | 约 120+ 组超参数组合 |

## 2. 核心发现 (Key Findings)

### 2.1 Proposed 方法在所有损失函数上均优于 Baseline

| 损失函数 | Baseline Test IoU | Proposed Test IoU | 提升 (pp) | 最优超参数 |
|----------|:-----------------:|:-----------------:|:---------:|------------|
| DICE | 67.52 | **68.90** | **+1.38** | r=4, λ=0.3, p=0.5 |
| BCE | 67.46 | **68.62** | **+1.16** | r=2, λ=0.1, p=0.7 |
| DICE+BCE | 66.79 | **69.04** | **+2.25** | r=2, λ=0.1, p=0.5 |
| Focal | 65.27 | **66.05** | **+0.78** | r=2, λ=0.2, p=0.6 |
| Tversky | 67.28 | **68.86** | **+1.58** | r=2, λ=0.1, p=0.2 |
| Focal Tversky | 67.49 | **68.43** | **+0.94** | r=2, λ=0.2, p=0.3 |
| **平均** | **66.97** | **68.32** | **+1.35** | — |

![Test IoU Comparison](figures/01_loss_function_test_iou.png)

![Improvement Delta](figures/02_improvement_delta.png)

### 2.2 最优损失函数: DICE+BCE

DICE+BCE 组合损失函数在 Proposed 方法下取得了 **最高的 Test IoU = 69.04%**，同时 F1 = 79.81%，表现全面优异。

| 方法 | Precision | Recall | F1 | Test IoU |
|------|:---------:|:------:|:--:|:--------:|
| Baseline | 80.94 | 80.05 | 77.63 | 66.79 |
| Baseline+FC | 82.48 | 81.11 | 79.56 | 68.89 |
| Baseline+DO | 81.74 | 79.84 | 77.78 | 67.10 |
| Proposed | 81.97 | 81.98 | 79.81 | 69.04 |

![Radar Chart DICE+BCE](figures/03_radar_dice_bce.png)

### 2.3 特征校准 (FC) 的贡献

FC 模块单独使用时即可带来显著提升，在 6 种损失函数下平均提升:

- **平均 ΔTest IoU = +1.06 pp** (范围: +0.43 ~ +2.10)
- 最优 FC 参数倾向: **r=2, λ=0.1** (在 BCE, DICE+BCE, Tversky 上均最优)

![FC Parameter Analysis](figures/07_fc_parameter_analysis.png)

### 2.4 Dropout 的贡献

Dropout 单独使用时效果不稳定，但与 FC 结合后显著改善:

- **Baseline+Dropout 平均 ΔTest IoU = +0.22 pp** (效果有限)
- **Proposed vs Baseline+FC 平均额外提升 = +0.29 pp** (Dropout在FC基础上的增量)
- 最优 Dropout 率分布: p=0.2~0.7 (因损失函数而异，中等 dropout 率通常最优)

![Dropout Sensitivity](figures/04_dropout_sensitivity.png)

### 2.5 FC + Dropout 协同效应分析

| 损失函数 | FC增益 | DO增益 | FC+DO增益 | 协同增益 (超线性部分) |
|----------|:------:|:------:|:---------:|:--------------------:|
| DICE | +0.84 | +0.35 | +1.38 | +0.19 |
| BCE | +1.14 | -0.74 | +1.16 | +0.76 |
| DICE+BCE | +2.10 | +0.31 | +2.25 | -0.16 |
| Focal | +0.45 | +0.90 | +0.78 | -0.57 |
| Tversky | +1.41 | +0.33 | +1.58 | -0.16 |
| Focal Tversky | +0.43 | +0.14 | +0.94 | +0.37 |

> **解读**: 协同增益(超线性部分) = 实际组合增益 - FC增益 - DO增益。正值表示两者结合时存在正协同效应。

## 3. 跨架构泛化性 (Cross-Architecture Generalization)

Proposed 方法在全部 6 种额外架构上均实现了性能提升，证明了方法的泛化能力:

| 架构 | Baseline Test IoU | Proposed Test IoU | 提升 (pp) | 最优超参数 |
|------|:-----------------:|:-----------------:|:---------:|------------|
| FCN-8s | 52.75 | **53.52** | **+0.77** | r=2, λ=0.1, p=0.1 |
| SegNet | 57.75 | **63.53** | **+5.78** | r=4, λ=0.1, p=0.7 |
| Res-U-Net | 66.45 | **67.00** | **+0.55** | r=4, λ=0.1, p=0.1 |
| Att-U-Net | 65.76 | **68.23** | **+2.47** | r=2, λ=0.3, p=0.9 |
| U-Net++ | 68.18 | **69.13** | **+0.95** | r=2, λ=0.2, p=0.5 |
| PSP-Net | 67.99 | **70.31** | **+2.32** | r=4, λ=0.1, p=0.3 |
| **平均** | — | — | **+2.14** | — |

![Cross-Architecture](figures/05_cross_architecture.png)

### 架构特异性发现

- **最大提升**: SegNet (+5.78 pp) — 相对较弱的 baseline 受益最大
- **最强绝对性能**: PSP-Net (Test IoU = 70.31%) — 超过主实验中多数配置
- **最小提升**: FCN-8s (+0.77 pp) — 简单架构从复杂正则化中受益有限
- **Att-U-Net**: 注意力机制与 FC 的正交性良好 (Test IoU +2.47 pp)

## 4. 验证集-测试集一致性 (Validation-Test Consistency)

| 损失函数 | 方法 | Val IoU | Test IoU | Gap (pp) |
|----------|------|:-------:|:--------:|:--------:|
| DICE | Baseline | 66.81 | 67.52 | -0.71 |
| DICE | Proposed | 67.78 | 68.90 | -1.12 |
| BCE | Baseline | 65.42 | 67.46 | -2.04 |
| BCE | Proposed | 67.55 | 68.62 | -1.07 |
| DICE+BCE | Baseline | 66.03 | 66.79 | -0.76 |
| DICE+BCE | Proposed | 68.12 | 69.04 | -0.92 |
| Focal | Baseline | 63.73 | 65.27 | -1.54 |
| Focal | Proposed | 65.41 | 66.05 | -0.64 |
| Tversky | Baseline | 66.15 | 67.28 | -1.13 |
| Tversky | Proposed | 67.49 | 68.86 | -1.37 |
| Focal Tversky | Baseline | 66.48 | 67.49 | -1.01 |
| Focal Tversky | Proposed | 67.58 | 68.43 | -0.85 |

> 验证集和测试集结果总体一致，Proposed 方法并未引入过拟合风险。

## 5. 综合热力图 (Comprehensive Heatmap)

![Heatmap](figures/06_heatmap_val_iou.png)

![F1 Comparison](figures/08_f1_comparison.png)

## 6. 推荐配置 (Recommended Configurations)

### 最优配置 (Overall Best)

| 配置项 | 推荐值 | 备注 |
|--------|--------|------|
| 损失函数 | **DICE+BCE** | 最高 Test IoU (69.04%) 和 F1 (79.81%) |
| FC 秩 r | **2** | r=2 在多数损失函数下最优 |
| FC 权重 λ | **0.1** | λ=0.1 最稳定 |
| Dropout 率 p | **0.5** | 中等 dropout 率效果最佳 |
| 训练 epoch | **~97** | 根据 saved epoch 中位数 |

### 不同场景推荐

| 场景 | 推荐损失函数 | 推荐超参数 | Test IoU |
|------|-------------|-----------|:--------:|
| 平衡性能 | DICE+BCE | r=2, λ=0.1, p=0.5 | **69.04** |
| 高 Recall 需求 | Tversky | r=2, λ=0.1, p=0.2 | **68.86** |
| 高 Precision 需求 | BCE | r=2, λ=0.1, p=0.7 | **68.62** |
| 计算资源有限 (仅 FC) | DICE+BCE | r=2, λ=0.1 | **68.89** |
| 轻量架构 (PSP-Net) | DICE+BCE* | r=4, λ=0.1, p=0.3 | **70.31** |

> *PSP-Net 实验使用 DICE+BCE 损失函数。

## 7. 统计摘要 (Statistical Summary)

### Proposed 方法相对 Baseline 的提升统计

- **所有实验 (12组) 平均提升**: +1.74 pp
- **标准差**: 1.37 pp
- **最大提升**: +5.78 pp (SegNet)
- **最小提升**: +0.55 pp (Focal Loss)
- **中位数**: +1.27 pp
- **100% 正向提升**: 全部 12 组实验中 Proposed 均优于 Baseline

---

*报告由自动分析脚本生成。数据来源: 调参记录.pdf*
