# 调参数据分析

数据来源：`调参记录.pdf`。本次从 PDF 中提取并规范化了 12 张表、222 条调参记录，结构化结果保存为 `tuning_data.csv`。

> 说明：PDF 中 Method 列的标签是跨多行居中排版，文本抽取时会落在组内中间行。分析时按参数形态重新归类：`r/lambda/p` 全为空为 Baseline；仅 `p` 为空为 Baseline+FC；仅 `r/lambda` 为空为 Baseline+Dropout；三者均有值为 Proposed。

## 主要结论

1. 在 6 组损失函数消融实验中，Proposed 方案的验证 IoU 均为组内最高，平均比 Baseline 高 1.55 个百分点；对应测试 IoU 平均高 1.35 个百分点。
2. 损失函数中最优配置是 DICE+BCE + Proposed：`r=2, lambda=0.1, p=0.5`，验证 IoU 为 68.12，测试 IoU 为 69.04，测试 F1 为 79.81。
3. Focal loss 整体明显偏弱：最佳验证 IoU 仅 65.41，最佳测试 IoU 66.17，低于 DICE/DICE+BCE/Tversky 系列。
4. 在不同模型架构实验中，PSP-Net + Proposed (`r=4, lambda=0.1, p=0.3`) 表现最好：验证 IoU 68.73，测试 IoU 70.31，测试 F1 80.83。
5. 架构迁移上收益最大的是 SegNet，最佳测试 IoU 从 57.75 提升到 63.53（+5.78）。FCN-8s 和 Res-U-Net 的增益较小但仍为正。
6. 有测试指标的记录中，验证 IoU 与测试 IoU 相关系数为 0.996，说明按验证 IoU 选参总体可靠；但 Att-U-Net 的最高验证行缺少测试指标，已单独在“最佳测试指标”表中给出可比较配置。

## 损失函数实验：按验证 IoU 选出的最优配置

| 表 | 实验 | 方法 | r | lambda | p | Val IoU | Val Δ | Test IoU | Test Δ | Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DICE loss function | Proposed | 4 | 0.3 | 0.5 | 67.78 | 0.97 | 68.90 | 1.38 | 79.51 |
| 2 | BCE loss function | Proposed | 2 | 0.1 | 0.7 | 67.55 | 2.13 | 68.62 | 1.16 | 79.43 |
| 3 | DICE+BCE loss function | Proposed | 2 | 0.1 | 0.5 | 68.12 | 2.09 | 69.04 | 2.25 | 79.81 |
| 4 | Focal loss function | Proposed | 2 | 0.2 | 0.6 | 65.41 | 1.68 | 66.05 | 0.78 | 77.37 |
| 5 | Tversky loss function | Proposed | 2 | 0.1 | 0.2 | 67.49 | 1.34 | 68.86 | 1.58 | 79.78 |
| 6 | Focal Tversky loss function | Proposed | 2 | 0.2 | 0.3 | 67.58 | 1.10 | 68.43 | 0.94 | 79.52 |

## 损失函数实验：各方法组最佳验证 IoU 均值

| 方法 | 平均最佳 Val IoU | 最低 | 最高 |
| --- | --- | --- | --- |
| Baseline | 65.77 | 63.73 | 66.81 |
| Baseline+Dropout | 66.04 | 64.63 | 66.66 |
| Baseline+FC | 67.04 | 65.29 | 67.72 |
| Proposed | 67.32 | 65.41 | 68.12 |

## 不同架构实验：按验证 IoU 选出的最优配置

| 表 | 实验 | 方法 | r | lambda | p | Val IoU | Val Δ | Test IoU | Test Δ | Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | FCN-8s | Proposed | 2 | 0.1 | 0.1 | 53.15 | 1.05 | 53.52 | 0.77 | 65.68 |
| 8 | SegNet | Proposed | 4 | 0.1 | 0.7 | 61.92 | 5.08 | 63.53 | 5.78 | 75.76 |
| 9 | Res-U-Net | Proposed | 4 | 0.1 | 0.1 | 66.02 | 1.45 | 67.00 | 0.55 | 77.86 |
| 10 | Att-U-Net | Baseline+FC | 2 | 0.3 | - | 67.30 | 2.82 | - | - | - |
| 11 | U-Net++ | Proposed | 2 | 0.2 | 0.5 | 68.19 | 1.32 | 69.13 | 0.95 | 79.98 |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.3 | 68.73 | 2.13 | 70.31 | 2.32 | 80.83 |

## 每张表中有测试指标的最佳测试配置

| 表 | 实验 | 方法 | r | lambda | p | Val IoU | Test IoU | Test Δ | Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DICE loss function | Proposed | 4 | 0.3 | 0.5 | 67.78 | 68.90 | 1.38 | 79.51 |
| 2 | BCE loss function | Proposed | 2 | 0.1 | 0.7 | 67.55 | 68.62 | 1.16 | 79.43 |
| 3 | DICE+BCE loss function | Proposed | 2 | 0.1 | 0.5 | 68.12 | 69.04 | 2.25 | 79.81 |
| 4 | Focal loss function | Baseline+Dropout | - | - | 0.3 | 64.63 | 66.17 | 0.90 | 77.35 |
| 5 | Tversky loss function | Proposed | 2 | 0.1 | 0.2 | 67.49 | 68.86 | 1.58 | 79.78 |
| 6 | Focal Tversky loss function | Proposed | 2 | 0.2 | 0.3 | 67.58 | 68.43 | 0.94 | 79.52 |
| 7 | FCN-8s | Proposed | 2 | 0.1 | 0.1 | 53.15 | 53.52 | 0.77 | 65.68 |
| 8 | SegNet | Proposed | 4 | 0.1 | 0.7 | 61.92 | 63.53 | 5.78 | 75.76 |
| 9 | Res-U-Net | Proposed | 4 | 0.1 | 0.1 | 66.02 | 67.00 | 0.55 | 77.86 |
| 10 | Att-U-Net | Proposed | 2 | 0.3 | 0.9 | 67.15 | 68.23 | 2.47 | 79.01 |
| 11 | U-Net++ | Proposed | 2 | 0.2 | 0.5 | 68.19 | 69.13 | 0.95 | 79.98 |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.3 | 68.73 | 70.31 | 2.32 | 80.83 |

## 全局 Top 10 验证 IoU

| 表 | 实验 | 方法 | r | lambda | p | Epoch | Val IoU | Test IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.3 | 100 | 68.73 | 70.31 |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.4 | 97 | 68.68 | - |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.1 | 98 | 68.59 | - |
| 12 | PSP-Net | Baseline+FC | 4 | 0.1 | - | 82 | 68.54 | - |
| 12 | PSP-Net | Baseline+FC | 4 | 0.3 | - | 100 | 68.52 | - |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.5 | 99 | 68.47 | - |
| 12 | PSP-Net | Baseline+FC | 4 | 0.2 | - | 100 | 68.35 | - |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.2 | 98 | 68.32 | - |
| 11 | U-Net++ | Proposed | 2 | 0.2 | 0.5 | 86 | 68.19 | 69.13 |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.7 | 99 | 68.16 | - |

## 全局 Top 10 测试 IoU

| 表 | 实验 | 方法 | r | lambda | p | Epoch | Val IoU | Test IoU | Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | PSP-Net | Proposed | 4 | 0.1 | 0.3 | 100 | 68.73 | 70.31 | 80.83 |
| 11 | U-Net++ | Proposed | 2 | 0.2 | 0.5 | 86 | 68.19 | 69.13 | 79.98 |
| 3 | DICE+BCE loss function | Proposed | 2 | 0.1 | 0.5 | 97 | 68.12 | 69.04 | 79.81 |
| 1 | DICE loss function | Proposed | 4 | 0.3 | 0.5 | 100 | 67.78 | 68.90 | 79.51 |
| 3 | DICE+BCE loss function | Baseline+FC | 2 | 0.1 | - | 93 | 67.72 | 68.89 | 79.56 |
| 5 | Tversky loss function | Proposed | 2 | 0.1 | 0.2 | 94 | 67.49 | 68.86 | 79.78 |
| 5 | Tversky loss function | Baseline+FC | 2 | 0.1 | - | 91 | 67.43 | 68.69 | 79.67 |
| 2 | BCE loss function | Proposed | 2 | 0.1 | 0.7 | 97 | 67.55 | 68.62 | 79.43 |
| 2 | BCE loss function | Baseline+FC | 2 | 0.1 | - | 88 | 67.43 | 68.60 | 79.40 |
| 6 | Focal Tversky loss function | Proposed | 2 | 0.2 | 0.3 | 99 | 67.58 | 68.43 | 79.52 |

## 调参建议

- 若只选一套损失函数，优先使用 DICE+BCE + Proposed (`r=2, lambda=0.1, p=0.5`)。
- 若以最终测试 IoU 为目标，当前记录中 PSP-Net + Proposed (`r=4, lambda=0.1, p=0.3`) 是最佳组合。
- `r=2` 在损失函数实验中更稳（6 组中 5 组最优），但在 SegNet/Res-U-Net/PSP-Net 上 `r=4` 更优；因此 `r` 应随主干架构调整。
- `p=0.5` 并非全局最优：损失函数最佳 `p` 分布在 0.2 到 0.7，架构实验甚至出现 0.1/0.3/0.9；建议围绕当前最佳点做小范围二次搜索，而不是固定使用同一个 dropout 概率。
- Att-U-Net 的最高验证配置 (`Baseline+FC, r=2, lambda=0.3`) 没有测试指标；如果需要严谨比较，应补跑该配置的测试集评估。
