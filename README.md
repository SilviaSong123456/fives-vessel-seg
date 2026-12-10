# FIVES 眼底血管分割：MONAI U-Net vs nnU-Net v2

在公开数据集 FIVES（800 张 2048×2048 彩色眼底图，正常 / AMD / DR / 青光眼各 200 张）上，用同一套固定划分和同一套评估代码，对比手写的 MONAI 2D U-Net 与自动配置的 nnU-Net v2（2D），并做逐张、分疾病类别的误差分析。

<!-- AUTO:HEADLINE:BEGIN -->
**测试集（FIVES 官方 200 张）最佳结果：nnunet，Dice = 0.9081 ± 0.0941，clDice = 0.9174**（原始 2048×2048 分辨率、视野 FOV 内计算，见下方结果表）
<!-- AUTO:HEADLINE:END -->

> 本 README 中带 `AUTO` 标记的区块由 `python -m src.report` 从 `results/` 下的 CSV/JSON 自动生成，**不手填任何数字**。

---

## 1. 数据

| 项目 | 说明 |
|---|---|
| 来源 | Figshare，DOI [10.6084/m9.figshare.19688169.v1](https://doi.org/10.6084/m9.figshare.19688169.v1)，单个 `.rar`（1,764,974,308 字节，MD5 `789c80dd5376a82063e27fa49192bac9`） |
| 论文 | Jin K, Huang X, Zhou J, et al. *FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation.* Scientific Data 9, 475 (2022). doi:10.1038/s41597-022-01564-3 |
| 许可 | Figshare 条目的元数据中**未列出明确许可证**，页面要求使用任何部分时引用上述论文。本仓库**不分发数据本体**，只提供下载脚本；如用于发表或商业用途，请先自行向作者 / 平台确认许可。 |
| 划分 | 官方 600 训练 / 200 测试。从 600 张训练图中按疾病类别分层抽 10%（60 张，每类 15 张）作验证集，`seed=42`。最终 540 / 60 / 200。 |
| 划分清单 | [`data/splits/fives_split.csv`](data/splits/fives_split.csv)（已提交；存在时脚本直接复用，不会重新随机） |
| 类别编码 | 文件名后缀 `_N/_A/_D/_G` → Normal / AMD / DR / Glaucoma |

预处理：所有图像以 `INTER_AREA` 缩放到 1024×1024（`configs/data.yaml: image_size`，可改为 512 快速试跑），标注缩放后以 0.5 阈值二值化。**评估一律回到原始 2048×2048 分辨率**：预测概率图双线性上采样后与原始标注比较。

FIVES 不提供 FOV（视野）掩膜，代码用阈值 + 形态学自动估计圆形视野（`src/utils.py: fov_mask`），所有指标只在 FOV 内计算（否则大片黑色背景会虚高 Specificity / AUC）。`--no-fov` 可关闭。

## 2. 方法

两条基线使用**相同的输入分辨率（1024）、相同的训练/验证/测试划分、相同的评估代码**，训练迭代预算大致对齐（约 1.3 万次迭代）。

### 基线 A：MONAI 2D U-Net（`configs/unet_baseline.yaml`）

| 项目 | 设置 |
|---|---|
| 网络 | `monai.networks.nets.UNet`，通道 32-64-128-256-512，4 次下采样，每层 2 个残差单元，InstanceNorm |
| 输入 | RGB，固定归一化到 [-1, 1]；可选绿色通道 / CLAHE（`configs/unet_green_clahe.yaml`） |
| 训练样本 | 每张 1024 图每个 epoch 随机裁 1 个 512×512 patch，batch 8 |
| 增强 | 随机旋转 ±30°（p=0.5）、水平/垂直翻转、亮度 ±10%、对比度 ±20% |
| 损失 | soft Dice + BCE（权重 1:1） |
| 优化 | AdamW（lr 1e-3，wd 1e-4），5 epoch 线性 warmup + 余弦退火到 1e-5，AMP，梯度裁剪 12 |
| 时长 | 200 epoch × 67 iter ≈ 13,400 次迭代 |
| 选模 | 每 5 epoch 在验证集上做滑窗推理（512 窗、25% 重叠、高斯加权），按验证 Dice 保存 `best.pt` |

### 基线 B：nnU-Net v2，默认 2D 配置（`configs/nnunet.yaml`, `scripts/04_nnunet.sh`）

* 1024×1024 RGB PNG 按 nnU-Net 自然图像格式转换（`Dataset501_FIVES`，一个 `_0000.png` 含 3 通道，标签 0/1）。
* `nnUNetv2_plan_and_preprocess -c 2d`，网络结构、patch、batch、归一化全部由 nnU-Net 自动决定。
* 用 `splits_final.json` 把 fold 0 固定为与 A **完全相同**的 540/60 划分；`FOLDS="0 1 2 3 4"` 可切换为分层 5 折（测试时 5 折集成）。
* 训练器 `nnUNetTrainer_FIVES_50ep`：与默认 `nnUNetTrainer` 完全相同，只把 epoch 数改为 50（50 × 250 = 12,500 次迭代），并每 10 个 epoch 存一次 checkpoint 以便 Colab 断线续训（官方 `_50epochs` 变体每 50 epoch 才存一次）。**注意：nnU-Net 默认是 1000 epoch**，这里为了在 Colab 上可完成并与 A 的迭代预算对齐而缩短，所以结论是“同等预算下”的比较，不代表 nnU-Net 的最佳性能。
* 预测默认使用 `checkpoint_final.pth`，`--save_probabilities` 输出概率图供 AUC 计算。本次提交的结果用的是 `checkpoint_best.pth`（`NNUNET_CHK=checkpoint_best.pth`）：`checkpoint_final.pth` 在 Google Drive 同步中丢失，而训练日志显示最后一个 epoch（第 49 个）正好刷新了最佳 EMA pseudo-Dice，因此两者是同一个 epoch 的权重。

nnU-Net 实际选出的配置：

<!-- AUTO:NNUNET_PLANS:BEGIN -->
| Key | Value |
|---|---|
| configuration | `2d` |
| patch_size | `[1024, 1024]` |
| batch_size | `3` |
| median_image_size_in_voxels | `[1024.0, 1024.0]` |
| spacing | `[1.0, 1.0]` |
| normalization_schemes | `['ZScoreNormalization', 'ZScoreNormalization', 'ZScoreNormalization']` |
| network_class | `dynamic_network_architectures.architectures.unet.PlainConvUNet` |
| n_stages | `9` |
| features_per_stage | `[32, 64, 128, 256, 512, 512, 512, 512, 512]` |
| strides | `[[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]]` |
| kernel_sizes | `[[3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3]]` |
| n_conv_per_stage | `[2, 2, 2, 2, 2, 2, 2, 2, 2]` |
| trainer | `nnUNetTrainer_FIVES_50ep` |
<!-- AUTO:NNUNET_PLANS:END -->

### 消融：+ soft-clDice 损失（`configs/unet_cldice.yaml`）

只改一处：在 A 的 Dice + BCE 上加 0.5 × soft-clDice（Shit et al., CVPR 2021，软骨架迭代 10 次），其余设置（数据、增强、优化器、200 epoch、随机种子）与 A 完全相同，用逐张配对 Wilcoxon 检验比较 Dice 与 clDice。结果和分析见第 4 节末尾。

### 训练记录

<!-- AUTO:TRAINING:BEGIN -->
| Method | GPU | Iterations / epochs | Train time (h) | Best val | Params |
|---|---|---|---|---|---|
| nnunet (nnUNetTrainer_FIVES_50ep, fold_0) | NVIDIA L4 | 50 epochs × 250 it | 1.541 | EMA pseudo-Dice 0.9396 | – |
| unet_baseline | NVIDIA L4 | 13400 it (200 epochs) | 0.604 | Dice 0.9375 (epoch 200) | 6.5M |
| unet_cldice | NVIDIA L4 | 13400 it (200 epochs) | 0.598 | Dice 0.9363 (epoch 200) | 6.5M |
<!-- AUTO:TRAINING:END -->

训练曲线：`results/figures/curve_unet_baseline.png`、`results/figures/curve_nnunet_fold0.png`。

## 3. 评估

测试集 200 张逐张计算（阈值 0.5，原始分辨率，FOV 内）：

* **Dice、IoU、Sensitivity、Specificity**：由逐张混淆矩阵计算。
* **AUC**：逐张像素级 ROC-AUC（10,000 分箱直方图实现，避免对每张约 300 万像素排序；在合成数据上与 sklearn 精确值的差异小于 1e-6）。
* **clDice**：预测骨架落在真实血管内的比例（拓扑精确率）与真实骨架被预测覆盖的比例（拓扑召回率）的调和平均，衡量血管**连通性**而非像素重叠。
* 报告均值 ± 标准差（样本标准差），总体 + 4 个疾病类别分别报告。
* A vs B（以及 A vs 消融）逐张 Dice / clDice 做**双侧配对 Wilcoxon 符号秩检验**。

逐张指标：`results/metrics/<method>_per_case.csv`；汇总：`results/tables/`。

## 4. 结果

<!-- AUTO:RESULTS:BEGIN -->
**Overall (test set, mean ± std over images)**

| Method | n | Dice | IoU | Sens | Spec | AUC | clDice |
|---|---|---|---|---|---|---|---|
| unet_baseline | 200 | 0.9041 ± 0.1029 | 0.8355 ± 0.1156 | 0.9047 ± 0.1184 | 0.9915 ± 0.0040 | 0.9913 ± 0.0229 | 0.9135 ± 0.1055 |
| nnunet | 200 | 0.9081 ± 0.0941 | 0.8407 ± 0.1092 | 0.9102 ± 0.1094 | 0.9918 ± 0.0036 | 0.9928 ± 0.0145 | 0.9174 ± 0.0949 |
| unet_cldice | 200 | 0.9027 ± 0.0996 | 0.8326 ± 0.1126 | 0.9075 ± 0.1144 | 0.9908 ± 0.0041 | 0.9917 ± 0.0185 | 0.9152 ± 0.1001 |

**By disease category**

| Category | Method | n | Dice | IoU | Sens | Spec | AUC | clDice |
|---|---|---|---|---|---|---|---|---|
| Normal | unet_baseline | 50 | 0.9198 ± 0.0309 | 0.8529 ± 0.0499 | 0.9196 ± 0.0493 | 0.9902 ± 0.0031 | 0.9948 ± 0.0046 | 0.9335 ± 0.0358 |
| Normal | nnunet | 50 | 0.9210 ± 0.0319 | 0.8551 ± 0.0515 | 0.9164 ± 0.0537 | 0.9911 ± 0.0026 | 0.9949 ± 0.0047 | 0.9344 ± 0.0375 |
| Normal | unet_cldice | 50 | 0.9181 ± 0.0309 | 0.8500 ± 0.0499 | 0.9236 ± 0.0463 | 0.9891 ± 0.0034 | 0.9943 ± 0.0051 | 0.9351 ± 0.0343 |
| AMD | unet_baseline | 50 | 0.9281 ± 0.0399 | 0.8681 ± 0.0615 | 0.9371 ± 0.0490 | 0.9909 ± 0.0051 | 0.9940 ± 0.0121 | 0.9355 ± 0.0489 |
| AMD | nnunet | 50 | 0.9311 ± 0.0399 | 0.8733 ± 0.0618 | 0.9380 ± 0.0458 | 0.9917 ± 0.0048 | 0.9946 ± 0.0104 | 0.9369 ± 0.0481 |
| AMD | unet_cldice | 50 | 0.9259 ± 0.0398 | 0.8643 ± 0.0613 | 0.9387 ± 0.0478 | 0.9902 ± 0.0050 | 0.9936 ± 0.0131 | 0.9357 ± 0.0483 |
| DR | unet_baseline | 50 | 0.9097 ± 0.0473 | 0.8375 ± 0.0760 | 0.9118 ± 0.0655 | 0.9917 ± 0.0038 | 0.9942 ± 0.0058 | 0.9189 ± 0.0501 |
| DR | nnunet | 50 | 0.9111 ± 0.0467 | 0.8398 ± 0.0753 | 0.9182 ± 0.0610 | 0.9915 ± 0.0037 | 0.9945 ± 0.0055 | 0.9201 ± 0.0508 |
| DR | unet_cldice | 50 | 0.9065 ± 0.0490 | 0.8323 ± 0.0780 | 0.9122 ± 0.0665 | 0.9911 ± 0.0038 | 0.9941 ± 0.0057 | 0.9189 ± 0.0515 |
| Glaucoma | unet_baseline | 50 | 0.8589 ± 0.1879 | 0.7835 ± 0.1952 | 0.8505 ± 0.2084 | 0.9933 ± 0.0029 | 0.9823 ± 0.0427 | 0.8660 ± 0.1892 |
| Glaucoma | nnunet | 50 | 0.8691 ± 0.1699 | 0.7947 ± 0.1811 | 0.8684 ± 0.1930 | 0.9929 ± 0.0028 | 0.9871 ± 0.0255 | 0.8784 ± 0.1674 |
| Glaucoma | unet_cldice | 50 | 0.8604 ± 0.1809 | 0.7837 ± 0.1883 | 0.8555 ± 0.2007 | 0.9928 ± 0.0029 | 0.9848 ± 0.0330 | 0.8710 ± 0.1780 |

**Paired Wilcoxon signed-rank test (per-image, two-sided)**

| A | B | Metric | Subset | n | mean(B−A) | median(B−A) | #B>A | p |
|---|---|---|---|---|---|---|---|---|
| unet_baseline | nnunet | dice | All | 200 | +0.0039 | +0.0018 | 137 | 1.63e-10 |
| unet_baseline | nnunet | dice | Normal | 50 | +0.0012 | +0.0012 | 33 | 0.0059 |
| unet_baseline | nnunet | dice | AMD | 50 | +0.0030 | +0.0031 | 39 | 1.21e-06 |
| unet_baseline | nnunet | dice | DR | 50 | +0.0014 | +0.0006 | 30 | 0.1487 |
| unet_baseline | nnunet | dice | Glaucoma | 50 | +0.0102 | +0.0018 | 35 | 1.49e-04 |
| unet_baseline | nnunet | cldice | All | 200 | +0.0040 | +0.0018 | 136 | 2.25e-07 |
| unet_baseline | nnunet | cldice | Normal | 50 | +0.0009 | +0.0007 | 35 | 0.0740 |
| unet_baseline | nnunet | cldice | AMD | 50 | +0.0015 | +0.0018 | 32 | 0.0275 |
| unet_baseline | nnunet | cldice | DR | 50 | +0.0012 | +0.0016 | 33 | 0.0740 |
| unet_baseline | nnunet | cldice | Glaucoma | 50 | +0.0124 | +0.0034 | 36 | 8.40e-06 |
| unet_baseline | unet_cldice | dice | All | 200 | -0.0014 | -0.0018 | 39 | 6.81e-17 |
| unet_baseline | unet_cldice | dice | Normal | 50 | -0.0017 | -0.0017 | 10 | 5.57e-07 |
| unet_baseline | unet_cldice | dice | AMD | 50 | -0.0022 | -0.0022 | 10 | 1.74e-07 |
| unet_baseline | unet_cldice | dice | DR | 50 | -0.0032 | -0.0025 | 8 | 9.36e-07 |
| unet_baseline | unet_cldice | dice | Glaucoma | 50 | +0.0015 | -0.0013 | 11 | 0.0058 |
| unet_baseline | unet_cldice | cldice | All | 200 | +0.0018 | +0.0004 | 117 | 0.0072 |
| unet_baseline | unet_cldice | cldice | Normal | 50 | +0.0016 | +0.0012 | 32 | 0.0061 |
| unet_baseline | unet_cldice | cldice | AMD | 50 | +0.0002 | +0.0002 | 29 | 0.4319 |
| unet_baseline | unet_cldice | cldice | DR | 50 | +0.0001 | +0.0003 | 28 | 0.5463 |
| unet_baseline | unet_cldice | cldice | Glaucoma | 50 | +0.0051 | +0.0006 | 28 | 0.1531 |
<!-- AUTO:RESULTS:END -->

### 消融结论：clDice 损失是一种取舍，不是免费提升

数字都来自上面的结果表、Wilcoxon 表和 `results/analysis/*_caliber_recall.csv`（U-Net 基线 → +clDice）：

* **连通性略升**：clDice 0.9135 → 0.9152，配对检验 p = 0.0072，但中位数差只有 +0.0004；按类别看只有正常组显著（p = 0.0061）。
* **召回升、精度降**：Sensitivity 0.9047 → 0.9075，Specificity 0.9915 → 0.9908；最细一档血管（r<2）的中心线召回 0.310 → 0.330。模型变得更“敢画”，找回了一些细血管，也多画了一些假阳性（DR 组孤立假阳性面积 2070 → 2339 像素/张）。
* **像素重叠略降**：Dice 0.9041 → 0.9027，p = 6.8e-17，200 张里只有 39 张变好。差异统计上显著，但幅度只有 0.0014。

解释：soft-clDice 惩罚的是骨架是否被覆盖、是否断开，而不是边界是否贴合，所以它把模型往“多画、画连”的方向推。在 1024 分辨率下，最细的血管本身已经很难看清，这一项能带来的召回提升有限，又以更多假阳性为代价。若要真正改善细血管，更可能有效的是提高输入分辨率（见 5.5）。

## 5. 误差分析

自动统计（`src/viz/error_analysis.py`）：

<!-- AUTO:ERRORS:BEGIN -->
**unet_baseline**

Centerline recall by vessel radius (all test images): r<2 (thin): 0.310, 2≤r<3: 0.565, 3≤r<5: 0.888, r≥5 (thick): 0.973

FP rate inside heuristic optic-disc region: 0.0197 vs. elsewhere in FOV: 0.0072

| Category | FP rate in disc | FP rate outside | isolated FP blobs / img | isolated FP area (px) / img |
|---|---|---|---|---|
| AMD | 0.0201 | 0.0077 | 2.04 | 759 |
| DR | 0.0195 | 0.0071 | 4.04 | 2070 |
| Glaucoma | 0.0216 | 0.0056 | 2.16 | 702 |
| Normal | 0.0174 | 0.0084 | 4.58 | 1335 |

Lowest-Dice images: test_123_G (Glaucoma, Dice 0.027), test_122_G (Glaucoma, Dice 0.033), test_136_G (Glaucoma, Dice 0.630), test_119_G (Glaucoma, Dice 0.650), test_114_G (Glaucoma, Dice 0.706)

**nnunet**

Centerline recall by vessel radius (all test images): r<2 (thin): 0.321, 2≤r<3: 0.572, 3≤r<5: 0.891, r≥5 (thick): 0.974

FP rate inside heuristic optic-disc region: 0.0167 vs. elsewhere in FOV: 0.0071

| Category | FP rate in disc | FP rate outside | isolated FP blobs / img | isolated FP area (px) / img |
|---|---|---|---|---|
| AMD | 0.0182 | 0.0071 | 2.64 | 824 |
| DR | 0.0177 | 0.0074 | 4.18 | 2031 |
| Glaucoma | 0.0178 | 0.0061 | 2.98 | 917 |
| Normal | 0.0130 | 0.0078 | 3.78 | 904 |

Lowest-Dice images: test_123_G (Glaucoma, Dice 0.023), test_122_G (Glaucoma, Dice 0.209), test_119_G (Glaucoma, Dice 0.679), test_136_G (Glaucoma, Dice 0.685), test_23_A (AMD, Dice 0.710)

**unet_cldice**

Centerline recall by vessel radius (all test images): r<2 (thin): 0.329, 2≤r<3: 0.572, 3≤r<5: 0.888, r≥5 (thick): 0.974

FP rate inside heuristic optic-disc region: 0.0196 vs. elsewhere in FOV: 0.0079

| Category | FP rate in disc | FP rate outside | isolated FP blobs / img | isolated FP area (px) / img |
|---|---|---|---|---|
| AMD | 0.0202 | 0.0084 | 1.96 | 714 |
| DR | 0.0195 | 0.0077 | 4.12 | 2339 |
| Glaucoma | 0.0218 | 0.0060 | 2.56 | 782 |
| Normal | 0.0168 | 0.0095 | 3.94 | 1317 |

Lowest-Dice images: test_122_G (Glaucoma, Dice 0.039), test_123_G (Glaucoma, Dice 0.066), test_136_G (Glaucoma, Dice 0.671), test_119_G (Glaucoma, Dice 0.677), test_23_A (AMD, Dice 0.708)
<!-- AUTO:ERRORS:END -->

图例：误差图中 **白 = 真阳性，红 = 假阳性，蓝 = 假阴性**。

### 5.1 Dice 最低的 5 张图（nnU-Net）

![](results/figures/nnunet/worst/rank1_test_123_G.png)
![](results/figures/nnunet/worst/rank2_test_122_G.png)
![](results/figures/nnunet/worst/rank3_test_119_G.png)
![](results/figures/nnunet/worst/rank4_test_136_G.png)
![](results/figures/nnunet/worst/rank5_test_23_A.png)

U-Net 基线的最差 5 张（`results/figures/unet_baseline/worst/`）中有 4 张与上面相同，说明这些是**数据本身难**，而不是某个模型特有的问题。

| 图像 | Dice（nnU-Net / U-Net） | 观察 |
|---|---|---|
| test_123_G | 0.023 / 0.027 | 严重欠曝且偏色，上方有一条黄色眩光带，血管几乎不可见；标注也只有少数主干。两个模型基本没有输出。 |
| test_122_G | 0.209 / 0.033 | 与上一张同类（同样的欠曝、偏色和眩光）。nnU-Net 至少找出了一段主干，U-Net 几乎为空。 |
| test_119_G | 0.679 / 0.650 | 豹纹状眼底，深层脉络膜血管清晰可见。模型把几段脉络膜血管误判为视网膜血管（红），又漏掉了一段走向一致的主干（蓝），两类血管不好区分。 |
| test_136_G | 0.685 / 0.630 | 整体偏暗、对比度低。主干基本找到，但周边较细的分支和视盘内的血管成段漏检（蓝）。 |
| test_23_A | 0.710 / 0.708 | 图像清晰，预测看起来完整，但误差图里几乎每根血管都是**一侧红、一侧蓝**，且方向一致，像是整幅标注相对图像平移了几个像素。这张图 Dice 低很可能主要反映**标注与图像的配准误差**，而不是分割错误（待验证：把标注平移几个像素后重新计算 Dice）。 |

**对类别差异的影响**：青光眼组的均值和标准差主要被前两张失败图拉低。去掉 test_123_G 和 test_122_G 后，nnU-Net 在青光眼组的 Dice 为 0.9005 ± 0.0677（n=48，含这两张时为 0.8691 ± 0.1699）；四个类别的 Dice **中位数**都在 0.92–0.94 之间（`results/metrics/*_per_case.csv`）。nnU-Net 在青光眼组的均值优势（+0.0102）远大于中位数优势（+0.0018），说明这个优势主要来自 test_122_G 这类极端图像。

### 5.2 细小血管漏检

![](results/figures/nnunet/caliber_recall.png)
![](results/figures/nnunet/example_thin_vessel_miss.png)

按血管半径（原始 2048 分辨率下的像素）统计，真实中心线被 nnU-Net 覆盖的比例：r<2 为 0.32，2≤r<3 为 0.57，3≤r<5 为 0.89，r≥5 为 0.97；U-Net 基线几乎相同（0.31 / 0.57 / 0.89 / 0.97）。粗血管几乎全部找到，**最细的一档只找到约三分之一**。

示例 test_5_A（AMD）位于黄斑附近，几根细血管穿过出血/色素改变区域，对比度很低，模型整段漏掉（蓝）。而这张图的整体 Dice 仍有 0.946，因为 Dice 主要由粗血管的像素决定，细血管漏检对它影响很小。这也是要同时报告 clDice 和按粗细分组召回的原因。

原因：(1) 训练和推理都在 1024 分辨率上，最细的血管下采样后只剩约 1 像素，甚至被平均掉；(2) 细血管对比度低，容易与背景纹理和病灶混在一起；(3) 细血管像素占比极小，在 Dice + BCE 损失中的权重很低。

### 5.3 视盘区域误检

![](results/figures/nnunet/example_optic_disc_fp.png)

用“FOV 内最亮的平滑区域”启发式定位视盘（黄圈）。视盘内的假阳性率为 0.0167（nnU-Net）/ 0.0197（U-Net），视盘外为 0.0071 / 0.0072，**约高 2.3–2.7 倍**。四个类别都是如此，正常组最低（0.0130）。

需要谨慎解读：(1) 视盘处血管最密集，血管边缘像素最多，单位面积上的边界误差本来就会偏高；(2) 自动选出的示例恰好是 test_23_A，它的误差主要来自 5.1 中提到的标注平移，在视盘这样血管密集的地方表现得最明显。因此这个指标只能部分反映“视盘边界被误判为血管”，要严格分析需要人工标注的视盘区域。

### 5.4 病灶被误分为血管

![](results/figures/nnunet/example_isolated_fp.png)

“孤立假阳性”指面积 ≥50 像素、且距离最近真实血管 ≥10 像素的假阳性连通域（不含视盘区域）。nnU-Net 下，每张图的孤立假阳性面积：**DR 组 2031 像素**，AMD 824、青光眼 917、正常 904，DR 组约为其他组的 2.2–2.5 倍（U-Net：DR 2070，其余 702–1335）。个数上 DR 组也最多（每张 4.18 个）。

示例 test_57_D（DR）中，模型预测出两条较宽的、两端变细的暗色条带（红），标注中没有。从形状和位置看，像 DR 中常见的火焰状出血，也可能是标注漏掉的血管，需要眼科医生确认。无论是哪种，都说明在 DR 图像上，模型对“暗色细长结构”缺乏区分血管和病灶的能力。正常组孤立假阳性的个数不少（每张 3.78 个）但面积小，更可能是标注漏掉的细小血管或豹纹状背景。

### 5.5 如果继续做，会怎么改进

1. **图像质量控制**：最差的两张都是严重欠曝、偏色的图。推理前加图像质量评估，不合格就拒判并提示重拍；训练时加入更强的亮度、gamma 和颜色增强，或做颜色归一化。
2. **分辨率**：在 2048 原图上做 patch 训练或多尺度输入，直接解决细血管在下采样后消失的问题；或做 512 vs 1024 的消融，量化分辨率的影响。
3. **损失与结构**：拓扑感知损失（clDice、skeleton recall loss）提升细血管召回和连通性；对细血管像素加权。
4. **标注质量**：test_23_A 显示可能存在标注与图像的配准偏移。可以对每张图搜索使 Dice 最大的小平移，统计有多少图受影响，必要时校正后再训练和评估。
5. **病灶鲁棒性**：引入带病灶标注的数据（如 IDRiD）做多任务学习或难例挖掘，减少出血被误判为血管。
6. **训练预算与泛化**：nnU-Net 跑满默认的 1000 epoch 和 5 折集成，作为性能上限参考；在 DRIVE、CHASE_DB1、HRF 上做跨数据集测试。

## 6. 复现

所有步骤均可单条命令运行，且可断点续跑（中断后重新执行同一命令即可）。

**Colab（推荐）**：打开 [`notebooks/FIVES_colab.ipynb`](notebooks/FIVES_colab.ipynb)，运行时选 GPU，按顺序运行即可。checkpoint 和结果保存在 Google Drive，断线后重跑会自动续训。

**本地 / 服务器**（Linux + NVIDIA GPU，已装 CUDA 版 PyTorch）：

```bash
bash scripts/00_setup.sh                                 # 安装依赖
bash scripts/01_download_data.sh                         # 下载 + MD5 校验 + 解压到 data/raw
bash scripts/02_prepare_data.sh                          # 划分 CSV + 缓存 1024 图
bash scripts/03_train_unet.sh configs/unet_baseline.yaml # 基线 A：训练 + 测试集预测
bash scripts/04_nnunet.sh                                # 基线 B：转换/规划/训练/预测
bash scripts/03_train_unet.sh configs/unet_cldice.yaml   # （可选）clDice 消融
bash scripts/05_evaluate.sh                              # 逐张指标 + 汇总表 + Wilcoxon
bash scripts/06_figures.sh                               # 误差分析图 + 刷新 README 自动区块
# 或一步到位：ABLATION=1 bash scripts/run_all.sh
```

**单张图推理**：

```bash
python -m src.infer --image some_fundus.png --out mask.png \
    --ckpt outputs/checkpoints/unet_baseline/best.pt --overlay overlay.png
```

权重文件不入库，统一放在 [Release v1.0](https://github.com/SilviaSong123456/fives-vessel-seg/releases/tag/v1.0)：下载其中的 zip，解压后得到 `unet_baseline_weights.pt`、`unet_cldice_weights.pt`、`fives_vessel.onnx`、`preprocess.json` 四个文件。`.pt` 权重内含模型参数和配置，可直接推理：

```bash
python -m src.infer --image some_fundus.png --out mask.png --ckpt unet_baseline_weights.pt
```

**环境**：依赖范围见 `requirements.txt`；实际运行的精确版本由 `run_all.sh` / notebook 冻结到 `results/env/pip_freeze.txt`，GPU 与 CUDA 信息在 `results/env/env_info.json`。随机种子固定为 42（数据划分、初始化、数据增强）；cuDNN 默认非确定性以换取速度（`train.deterministic: true` 可开启），因此重复训练的结果可能有小幅波动。

## 7. 仓库结构

```
configs/      data.yaml, unet_baseline.yaml, unet_cldice.yaml, unet_green_clahe.yaml, nnunet.yaml
src/data/     prepare.py（发现文件、划分、缓存）, dataset.py, transforms.py
src/models/   unet.py
src/          losses.py, train.py, inference.py, predict.py, infer.py, nnunet_tools.py, report.py
src/eval/     metrics.py, evaluate.py, compare.py
src/viz/      error_analysis.py
deploy/       export_onnx.py, infer.py, check_consistency.py, benchmark*.py, app.py, api.py, Dockerfile
scripts/      00_setup.sh … 06_figures.sh, run_all.sh
notebooks/    FIVES_colab.ipynb
data/splits/  fives_split.csv, nnunet_case_mapping.csv
results/      metrics/, tables/, figures/, analysis/, train_logs/, nnunet/, env/
tests/        make_fake_fives.py（用合成数据测试流程，不需要真实数据）
```

## 8. 局限性

* **单一数据集**：只在 FIVES 上训练和测试，未做跨数据集（DRIVE / CHASE_DB1 / HRF 等）泛化测试；FIVES 图像来自单一中心、单一设备。
* **分辨率折中**：在 1024 上训练，评估时上采样回 2048，最细的血管受下采样影响。
* **训练预算缩短**：nnU-Net 只训练 50 epoch、单折，低于其默认设置。
* **FOV 与视盘为启发式估计**，不是人工标注；“孤立假阳性”只是病灶误检的代理指标，未与病灶标注对照。
* **标注质量**：至少一张测试图（test_23_A）看起来存在标注与图像的整体平移，测试集指标中混有标注误差；两张严重欠曝的青光眼图像对均值影响很大，因此同时报告了中位数。
* **消融只跑了一次（单个随机种子）**：clDice 带来的变化只有千分之几，没有多种子重复，无法排除训练随机性的影响。
* **复现说明**：本次 U-Net 预测使用的是第 200 个 epoch 的 `last.pt`（最佳验证分数正好出现在第 200 个 epoch，与 `best.pt` 为同一权重），nnU-Net 使用 `checkpoint_best.pth`（同为第 49 个 epoch），原因见第 2 节。
* 标注由单一标注流程给出，未评估标注者间一致性；测试集只有 200 张，按类别仅 50 张/类。

## 9. 部署：ONNX + numpy 推理、测速、Gradio Demo、Docker

`deploy/` 把 nnU-Net 模型做成**不依赖 PyTorch 和 nnU-Net** 的推理服务：

* `export_onnx.py`：从 nnU-Net v2 的 checkpoint 导出网络（ONNX opset 17，batch 维动态），并把复刻预处理所需的参数写入 `preprocess.json`。ONNX 里只有网络本身。
* `infer.py`：只用 numpy / scipy / OpenCV / onnxruntime，复刻得到 README 主结果的整条流程：2048→1024 缩放（与训练数据相同的 `INTER_AREA`）→ 裁掉全零边框 → 逐通道 z-score → 高斯加权滑窗 → 镜像 TTA（对 logits 取平均，4 个方向合成一个 batch 一次前向）→ softmax → 还原裁剪 → 双线性上采样回原图 → 0.5 阈值。
* `check_consistency.py`：在 200 张测试图上，把 `infer.py` 的输出与 `nnUNetv2_predict` 的输出逐像素对比，并用本仓库同一套评估代码算 Dice。
* `benchmark.py` / `benchmark_torch.py`：单张 2048×2048 端到端耗时，ONNX Runtime 与 PyTorch 基线分开进程测。
* `app.py`（Gradio）、`api.py`（FastAPI）、`Dockerfile`（CPU 镜像，不含 torch）。

<!-- AUTO:DEPLOY:BEGIN -->
**ONNX 推理与 nnU-Net 官方推理的一致性**（测试集 200 张，在 1024×1024 网络分辨率上比较）

| 设置 | 掩膜逐像素一致率（均值 / 最差一张） | 不一致像素 / 张 | 不一致像素占血管像素 | 概率最大绝对差 |
|---|---|---|---|---|
| TTA 开（CUDAExecutionProvider） | 99.9987% / 99.9948% | 13.5 | 0.018% | 7.63e-02 |
| TTA 关（CUDAExecutionProvider） | 99.9983% / 99.9924% | 17.6 | 0.023% | 1.17e-01 |

单个 patch 的 logits：ONNX 与 PyTorch 最大绝对差 7.90e-04（`export_onnx.py` 导出时检查，checkpoint `checkpoint_best.pth`，fold 0）。

**测试集指标（同一套评估代码：2048 原分辨率、FOV 内）**

| 推理实现 | 镜像 TTA | Dice | clDice | Sens | Spec |
|---|---|---|---|---|---|
| nnUNetv2_predict (PyTorch) | on | 0.9081 ± 0.0941 | 0.9174 | 0.9102 | 0.9918 |
| ONNX + numpy (deploy/infer.py) | on | 0.9081 ± 0.0941 | 0.9174 | 0.9102 | 0.9918 |
| nnUNetv2_predict (PyTorch) | off | 0.9043 ± 0.0959 | 0.9146 | 0.9079 | 0.9913 |
| ONNX + numpy (deploy/infer.py) | off | 0.9043 ± 0.0960 | 0.9146 | 0.9079 | 0.9913 |

nnunet_onnx vs nnunet_pt_tta：逐张 |ΔDice| 均值 1.59e-05，最大 1.58e-04。

nnunet_onnx_notta vs nnunet_pt_notta：逐张 |ΔDice| 均值 1.78e-05，最大 3.55e-04。
镜像 TTA 带来的 Dice 变化（官方实现）：均值 +0.0037，中位数 +0.0027。

**单张 2048×2048 端到端推理耗时**（缩放→裁剪→归一化→网络→softmax→上采样→阈值，不含读图；预热后取中位数）

| 实现 | 配置 | 硬件 | 中位数 (s) | P90 (s) | 次数 |
|---|---|---|---|---|---|
| PyTorch + nnU-Net | CUDA, no TTA | Tesla T4 | 0.319 | 0.327 | 30 |
| PyTorch + nnU-Net | CUDA, TTA x4 | Tesla T4 | 0.517 | 0.592 | 30 |
| PyTorch + nnU-Net | CPU, no TTA | CPU（1 线程） | 9.047 | 9.858 | 5 |
| PyTorch + nnU-Net | CPU, TTA x4 | CPU（1 线程） | 37.770 | 38.366 | 5 |
| ONNX Runtime 1.32.0 | CPU, no TTA | Intel(R) Xeon(R) CPU @ 2.00GHz (2 vCPU) | 5.793 | 6.634 | 5 |
| ONNX Runtime 1.32.0 | CPU, TTA x4 (batched) | Intel(R) Xeon(R) CPU @ 2.00GHz (2 vCPU) | 23.624 | 24.270 | 5 |
| ONNX Runtime 1.32.0 | GPU, no TTA | Tesla T4 | 0.197 | 0.205 | 30 |
| ONNX Runtime 1.32.0 | GPU, TTA x4 (sequential) | Tesla T4 | 0.601 | 0.634 | 30 |
| ONNX Runtime 1.32.0 | GPU, TTA x4 (batched) | Tesla T4 | 0.665 | 0.700 | 30 |

ONNX 模型 236.7 MB；Docker 镜像（CPU）515 MB（`docker images` 的 CONTENT SIZE）/ 解压后占用磁盘 1.67 GB。
<!-- AUTO:DEPLOY:END -->

**解读**（数字见上表，测速在 Colab 的 Tesla T4 上进行）：

* **复刻是对的**：与官方推理相比，掩膜逐像素一致率 99.999%，每张只有十几个像素不同，测试集 Dice 在四位小数上完全相同（开 TTA 0.9081，关 TTA 0.9043）。剩下的微小差异来自官方推理在 GPU 上用 fp16 autocast，ONNX 是 fp32。
* **GPU、不开 TTA 时更快**：ONNX Runtime 0.197 s，PyTorch + nnU-Net 0.319 s。
* **GPU、开 TTA 时反而更慢**：ONNX 0.60 s（逐次）/ 0.66 s（合成 batch），PyTorch 0.52 s。原因：nnU-Net 在 GPU 上做翻转并用 fp16 计算，而 `infer.py` 在 CPU 上用 numpy 翻转、拷贝 4 份 fp32 数据再送进 GPU。把 4 个方向合成一个 batch 在 T4 上没有带来提速。下一步可以把翻转做进 ONNX 图里、或导出 fp16 模型。
* **镜像 TTA 的取舍**：Dice 平均 +0.0037（中位数 +0.0027），ONNX GPU 耗时约变为 3 倍。延迟敏感的场景可以关掉 TTA。
* **CPU 数字只能粗看**：Colab 只有 2 个 vCPU；PyTorch 基线测得只用了 1 个线程，而 ONNX Runtime 用了 2 个，所以 CPU 一栏的对比不完全公平，没有用来下结论。
* 部署流程里重新跑了一次官方推理（`nnunet_pt_tta`），与主结果表的 `nnunet` 逐张 Dice 最大相差 8.3e-5（GPU 型号不同、数值非确定性），主结果表未改动。

![](results/figures/deploy_demo_overlay.png)

说明：README 主结果中 nnU-Net 的 0.908 是**单折（fold 0）、`checkpoint_best.pth`、开镜像 TTA**（`nnUNetv2_predict` 默认），输入为缩放到 1024 的图像。上表分别给出开 / 关 TTA 的结果，不同设置的数字不要混用。

**启动**（从 [Release v1.0](https://github.com/SilviaSong123456/fives-vessel-seg/releases/tag/v1.0) 下载 zip，把解压出的 `fives_vessel.onnx` 和 `preprocess.json` 放到 `deploy/models/`）：

```bash
cd deploy
docker build -t fives-demo .
docker run --rm -p 7860:7860 fives-demo                     # Gradio：浏览器打开 http://localhost:7860
docker run --rm -p 8000:8000 fives-demo uvicorn api:app --host 0.0.0.0 --port 8000
curl -F file=@fundus.png "http://localhost:8000/segment?tta=true" -o mask.png
```

**Docker 实测**（Windows 笔记本，Docker Desktop 29.10.1，WSL 2 后端）：镜像构建成功，`docker run` 后在浏览器打开 Gradio 页面即可上传眼底图分割。镜像内检查 `importlib.util.find_spec('torch')` 和 `find_spec('nnunetv2')` 均为 `None`，确认推理服务完全不依赖 PyTorch / nnU-Net。笔记本 CPU 上对 FIVES 测试图 `test/Original/1_A.png`（2048×2048）开 TTA 推理 12.58 s（单次，页面显示）。非正方形输入会先补黑边成正方形再缩放，避免变形。

Gradio 界面（Docker 容器内运行，输入为 FIVES 测试图 1_A）：

![](results/figures/gradio_demo_1.png)
![](results/figures/gradio_demo_2.png)

不用 Docker 时：`pip install -r deploy/requirements.txt && cd deploy && python app.py`。

**仅供研究演示，不是医疗器械，不可用于临床诊断。** Demo 截图只使用 FIVES 测试集图像，数据来源与许可见第 1 节。

## 引用

```bibtex
@article{jin2022fives,
  title   = {FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation},
  author  = {Jin, Kai and Huang, Xingru and Zhou, Jingxing and Li, Yunxiang and Yan, Yan and Sun, Yibao and Zhang, Qianni and Wang, Yaqi and Ye, Juan},
  journal = {Scientific Data}, volume = {9}, pages = {475}, year = {2022},
  doi     = {10.1038/s41597-022-01564-3}
}
```

同时请引用 MONAI 与 nnU-Net（Isensee et al., Nature Methods 2021）以及 clDice（Shit et al., CVPR 2021）。
