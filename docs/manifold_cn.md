# 拆分 Δ：选择项与逼近项

`capacity_lens.manifold`

纯算术：三个损失在别处测得（训练留在 `experiments/`），本模块把它们变成两项，并附上实验要求的说明。

## 定义

$$\Delta = \Delta_{sel} + \Delta_{approx}$$

$$\Delta_{sel} = L_{probe}(\theta_{ERM}) - L_{probe}(\theta^{\dagger})$$

$$\Delta_{approx} = L_{probe}(\theta^{\dagger}) - \min_{\theta} L_{probe}(\theta)$$

`theta_dagger` 是零损失流形 `M_fit = {theta : L_fit(theta) = min L_fit}` 上最好的点。两者相加按定义等于 Δ，
所以拆分本身不可能错；只有"两项可独立控制"这个断言可能错。

## API

| 函数 | 含义 |
| --- | --- |
| `decompose_delta(probe_loss_erm, probe_loss_manifold_best, probe_loss_oracle)` | 两项、恒等式残差，以及 `independent_terms_supported=False` |
| `band_tolerance(fit_loss_star, eps)` | 代替精确流形所用的容差带 `(1+eps) * L_fit*` |
| `corrected_gain(probe_gain, factor)` | 用实测因子把探针测得的收益换算成预期真实收益 |

## 实测

| 量 | 值 |
| --- | --- |
| 两项的独立性 | **45 次运行、95% CI 下 18 个比较只有 1 个干净**（被否证） |
| 选择项，plain / 噪声增强 / 标签平滑（h=8） | +0.543 / **+0.121** / **+0.162** |
| 逼近项，plain / 噪声增强 / 标签平滑（h=8） | +0.209 / **+0.422** / **+0.444** |
| 探针测得的选择项 vs 同一解在测试集上 | 0.32–0.60 vs **0.06–0.13**（高估 4–5 倍） |

## 能声明 / 不能声明

| 可以声明 | 不能声明 |
| --- | --- |
| Δ 可拆成选择项与逼近项（恒等式） | 两项互相独立，或各自由自己的干预控制 |
| 容量降低逼近项（−0.21 … −0.43） | 它不碰选择项 |
| 选择侧干预降低选择项（−0.09 … −0.42） | 它们降选择项时不抬逼近项 |
| 探针测得的收益高估真实收益 4–5 倍 | 该修正因子能迁移到别的数据集 |

## 适用范围

MNIST，MLP 宽度 8/64/256，2000/2000/2000 划分，5 个种子；流形是罚函数带（epsilon 0.10、lambda 50），
不是精确投影。没有 CNN，也没有第二个数据集。
