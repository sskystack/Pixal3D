# 半径 1 内的局部 latent 移植

| 干预 | 供体→受体 | 替换 token 数 | 首失门 logit | 原四角 | 原面覆盖 | 射线深度差（格） |
| --- | --- | --- | --- | --- | --- | --- |
| head_neighbors_without_center | SDPA → BF16 | 20 | +36.438 | 4/4 | 是 | -0.244 |
| head_bf_into_sd_r1 | BF16 → SDPA | 21 | -5.672 | 0/4 | 否 | -143.654 |
| head_q178 | SDPA → BF16 | 5 | +31.141 | 4/4 | 否 | -0.360 |
| head_q189 | SDPA → BF16 | 16 | -8.023 | 0/4 | 否 | 漏底 |
| shell_neighbors_without_center | SDPA → BF16 | 17 | +37.375 | 0/4 | 否 | 漏底 |
| shell_bf_into_sd_r1 | BF16 → SDPA | 18 | -40.500 | 0/4 | 否 | -373.838 |
| shell_q91 | SDPA → BF16 | 13 | +125.688 | 4/4 | 是 | +0.015 |
| shell_without_q91 | SDPA → BF16 | 5 | -41.656 | 0/4 | 否 | 漏底 |
| shell_q112 | SDPA → BF16 | 4 | -41.781 | 0/4 | 否 | 漏底 |
| shell_without_q112 | SDPA → BF16 | 14 | +125.562 | 4/4 | 是 | +0.007 |
| shell_q123 | SDPA → BF16 | 1 | -39.719 | 0/4 | 否 | 漏底 |
| shell_without_q123 | SDPA → BF16 | 17 | +124.875 | 4/4 | 是 | +0.009 |

每行只在本点半径 1 内改动列出的 latent。各 Q 块由真实 64-token 邻居布局定义。按 Q 块挑选最终 latent 是 decoder 输入干预，不能单独证明对应 K 路由致因。
