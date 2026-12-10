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
