# 子集代表度（rho'）与对偶的驻点度

`capacity_lens.represent`

标出**不像**全集的子集，并给出对偶量：只用该子集求出的解，离"全集驻点"有多远。

## API

| 函数 | 含义 |
| --- | --- |
| `calibrate_threshold(baseline)` | `tau = max(1.5 * q95(baseline), 2.0)`，并报告基线是否足够（>= 10） |
| `subset_rho_prime(aligns, baseline)` | `rho' = align / median(baseline)`，无量纲 |
| `align_report(aligns, baseline, window_steps)` | 每个子集的判决、强制的适用性块，以及边界清单 |
| `window_from_trace(budgets, rhos, threshold)` | 用**你自己的**实测轨迹算窗口，而不是信默认值 |
| `subset_stationarity(norm_full_grad_at_subset, baseline)` | `rho'` 的对偶：子集解离全集驻点有多远 |

## 实测

| 量 | 值 |
| --- | --- |
| 三个数据集上的阈值平台 | 下界 1.30–2.61，上界 12.4–15.9 |
| MNIST 报告上的判决准确率 | **9/9** |
| 基线数量足够时的稳定性 | CV 8.4% / 8.1% / 3.9%（基线少时 36%） |
| 仓库默认的适用窗口 | 秩相关到约 100 步仍为 0.900，到 1000 步降为 0.600（**在 MNIST/MLP 上测得**） |
| 类别偏移下 `rho'` 的量级 | 5.53–29.24，而代表性子集是 0.86–1.48 |

## 能声明 / 不能声明

| 可以声明 | 不能声明 |
| --- | --- |
| 某子集**不像**全集 | 挑出最好子集的排序 |
| 带预算限定的陈述，且输出里写明窗口来源 | 默认的 100 步适用于你的模型 |
| 跨任务可比的无量纲分数 | 没有基线也能迁移的阈值 |
| 子集解是否接近全集驻点 | 任何按子集的精度预测 |

## 适用范围

适用窗口默认是 100 步，**在本仓库的 MNIST + 小 MLP 上测得**；报告会明确写出来（`window_source`、
`window_measured_on`、`caveat`）。要替换它就传 `window_steps`，或用 `window_from_trace` 喂你自己的实测值。
