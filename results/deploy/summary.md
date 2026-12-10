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

ONNX 模型 236.7 MB。
