# 更新日志（CHANGELOG）
## 未发布（1.2.0）—— 逐批 Δ 与歧义下界

### 新增
- `capacity_lens.batch_delta`：逐批数据的代价记账，以及训练期的在线仪表。
  `per_batch_delta`（Δ(b) = 只用该批训练的解在探针集上的损失 - 全集解）、`delta_summary`（均值/标准差/
  变异系数/极值）、`rank_batches`、`select_batches`（high/low/middle/random 分层，确定性）、
  `online_step_delta`（每步 `-lr * <g_probe, g_b>`）、`track_probe`、`probe_signal`。
  实测：CV 0.213 且可复现；等大小等熵下高 Δ 比低 Δ 高 +0.0107；类内难样本比易样本高 +0.0552；
  按 Δ 加权**比随机更差**（0.8712 vs 0.8752）；在线值与真实探针损失的秩相关 -0.969，
  但它是**仪表**，不是坏数据探测器。
- `capacity_lens.ambiguity`：库中**唯一无条件**的界。若评测集中真正歧义的样本占 `eta`，则对**任何**模型
  `P_e >= eta/2`；另附 `accuracy_ceiling` 与 `check_floor` 审计。在 `eta = 0.0 ... 0.6` 的注入设置中
  **7/7** 成立。不需要对模型、优化器或假设空间做任何假设。
- 文档：`docs/batch_delta`、`docs/delta-decomposition`、`docs/ambiguity`（含 `_cn`），每篇都带
  「能声明 / 不能声明」两张表。

### 变更
- `__version__` 为 `1.2.0`。**未修改任何现有实现**：扩展只追加导出。
- `tests/run_all.py` 多注册两个测试模块。

### 说明
- 零损失流形分解 `Δ = Δ_sel + Δ_approx` 是恒等式，但"两项各自由自己那一侧干预控制"这个断言**被否证**
  （45 次运行、95% CI 下 18 个比较只有 1 个干净）。探针测得的 Δ 把可实现收益高估 4–5 倍。

## 未发布（1.1.0）—— 损失单位的扩展

### 新增
- `capacity_lens.cost`：**损失单位**的约束代价（`constraint_cost`，30 次 CG Hessian-向量积）、
  **可证下界**（`certify_lower`）、受约束局部最优检验（`is_constrained_local_min`）、
  仅用于排序的对齐先验（`alignment_prior`）。**不声明上界**：真实路径上 Hessian 最小特征值为负（4/4 格），
  强凸不成立。
- `capacity_lens.capacity_probe`：记忆容量，**四条可复现规则写进返回值**（预算、饱和验证、抽样≥5、架构回显）。
  未饱和时返回**下界 + 告警**，而不是容量。
- `capacity_lens.represent`：子集代表度 `rho'`、阈值标定 `tau = max(1.5*q95(baseline), 2.0)`、
  报告**必带 `validity.window_steps`**（该信号与重训后损失的秩相关在 ~100 步内为 0.900，到 1000 步降为 0.600）。
- `capacity_lens.bit_curves`：激活比特与剪枝曲线（饱和宽度、断崖与安全数量）。
- `capacity_lens.tradeoff`：由两条率–失真曲线做编码器选型（交叉点与自编码器地板）。
- 文档：`docs/cost`、`docs/capacity_probe`、`docs/represent`、`docs/bit_curves`、`docs/tradeoff`（含 `_cn`），
  每篇都带「能声明 / 不能声明」两张表。

### 变更
- `__version__` 现为 `1.1.0`。**未修改任何现有实现**：扩展只追加导出。
- `tests/run_all.py` 注册了六个新测试模块。

### 说明
- `python tests/run_all.py` 报告 **200 passed**（原有 128 + 新增 72）。新测试可被 pytest 收集
  （在不装 pytest 的情况下用替代收集器验证过），同时也走零依赖路径。


`capacity_lens` 包的所有值得一提的变更。版本号只在源码树内递增；**尚未发布到 PyPI**，
所以请把版本号当作开发里程碑，而不是发行版。

## 1.0.0 — 2026-11-07

### Added
- 新增 `capacity_dataset`：数据集报告（重复、饱和点、复核报价）、编解码归因
  （`codec_report`、`latent_report`）与一条命令的演示。运行时依赖不变（仅 torch）。

## 0.9.0 — 2026-10-30

### Added
- **策略层（启发式，非严格）**：`retention_curve`（多个 K 的保留率，探针只训一次；与逐 K 测量完全一致，
  约 **2.2×** 更快）、`shortlist_rank_allocations`（同预算候选各做一次前向打分，返回前 k），以及
  `budget_ladder` 与 `choose_operating_point`（每档预算下的最优分配、拐点、以及一维成本偏好）。
  另导出：`STRATEGY_DISCLAIMER`、`FLAT_TOL`、`REF_FLOOR`。**每个策略输出都声明"这不是界"**。

### Fixed
- 当模型参数预算低于最小分配（例如单个较小的 `nn.Linear`）时，候选生成会**死循环**；现在改为
  不产生候选并如实返回 `allocation_freedom = False`，不再挂起。

## 0.8.0 — 2026-10-25

### Added
- `plan_rank_allocation`、`uniform_rank_allocation`、`rank_plan_accuracy`、`rank_parameter_count` 与
  `MIN_RANK`：**零训练的秩分配**。搜索是在**整网验证精度**上的坐标下降，只用前向；守卫**绝不把某层压到
  `MIN_RANK` 以下**，因为秩饥饿不可逆（实测保留率 −0.205，6 个种子里 0 个能救回）。注水式参照会**花满**
  预算 —— "所有层同一个秩"会被最小的秩上限拖住。在**合格实例**（参照精度 ≥ 0.4）上测得：用这个分数排序
  得到的 **top-3 每次都包含穷举最优**（少 **5.3×** 微调，Spearman ρ 中位 **0.90**）。在一个 10.4M 参数的
  实例上，为验证这一点把 16 个候选**全部微调过**；若只跑 top-3，代价**本应是 7.1 分钟而不是 37.6 分钟**。

## 0.7.0 — 2026-10-15

### Added
- `capacity_lens/compress.py`：压缩预算顾问。**可证**一侧：`task_info_floor`（Fano，需传经验 `h_y`，
  并在"均衡类别默认值不成立"时由 `balance_warning` 报警）、`capacity_floors`（码本 / 容量 / 每维比特下界）、
  `veto`（**只是必要条件**的 `capacity < R_IB` 否决门）、以及 `tightness_interval` —— 它把真实的任务相关松紧夹在
  `I_lb / R_IB` 与 `H(y) / R_IB` 之间，**已登记：MNIST ≤1.253×、CIFAR-10 ≤1.917×**，即在匹配单位下证书**可证是紧的**。
  **实测**一侧（零训练）：`partition_retention`（硬量化在 K=64 时只保留 `I(z;y)` 的 **0.15–0.75**，且始终低于 1）与
  `partition_ceiling`（**松 2–3×**，只在方向可靠）。
- `python -m capacity_lens.compress`：把可证报告做成命令行（含 `--selftest`）；实测部分需要训练好的模型，
  因此留在实验侧驱动脚本里。
- `docs/compression-advisor.md`（含 `_cn` 孪生）：说明本模块的证据分级 ——
  **【可证】/【实测】/【归档】/【估计·松】** —— 以及它拒绝掩盖的边界（地板比实用拐点低 10–30×；
  秩饥饿不可逆、位宽饥饿可被 QAT 找回；只能用验证集上的整网评估来分配；每堵墙都是协议相对的）。
- `tests/test_compress_advisor.py`：把已登记数值钉住（`R_IB` 1.8367 / 1.2009、两条区间、否决门边界、
  MNIST 上退化的比特下界），使算术上的变化在 CI 里暴露，而不是在报告里。

## 0.6.1 — 2026-10-05

### Added
- `k_wall_band(k_list, accs, acc_ref, rel_tols=(0.05, 0.10, 0.15))`：在多个保留率容差下给出实测墙。
  墙是一次阈值穿越，所以在平坦的落差曲线上，它的取值有一部分来自判据而不是容量 —— 实测：保留率差 2 个点，
  就把定位到的墙从 2048 挪到 512（`docs/scale-axes.md`，A2）。`preflight_report` 现在返回
  该容差带（`wall_band`），在 `items` 里暴露它（`wall_band`、`wall_band_wide`），并在容差带摆动达 4 倍及以上时
  把它写进判定，因为"把它当区间引用、而不是当数字"才是一个对敏感性敏感的回答的诚实形式。

## 0.6.0 — 2026-09-30

### Added
- `excluded_set`、`coverage`、`false_exclusions` 现在属于这个包。它们是产品的头号规则
  （`log K < R_IB` ⇒ 该瓶颈可证地装不下这个任务），此前只能从实验脚本里拿到；
  一条作为*产品*发布的规则就该住在库里。
- `pyproject.toml`：库可以 pip 安装（`pip install -e .`），版本从 `capacity_lens.__version__` 动态读取，
  构建出的 wheel **只**含 `capacity_lens/` 加许可证 —— `experiments/`（证据）与 `reference/`（文档）
  留在仓库里。
- `tests/`：71 条用例，覆盖库的实现不变量与已发布规则，外加实验脚本的预注册判据函数。
  用 pytest **或** `python tests/run_all.py` 都能跑（已验证的 GPU 环境有 torch 但没有 pytest）。

### Removed
- `TrainMonitor` 的 `overfit` 标志（`H(Z) > R_IB`）与 `step()` 的 `task_mi_estimate` 参数。
  这个方向不只是未验证，而是不成立：`H(Z)` 是 `I(X;T)` 的表征熵**上**界，会系统性高估任务信息
  （实测 5.36 nats vs 任务真值 4.16），所以这个比较是在估计器自身的偏差上触发的。容量 vs 任务的问题
  改由 Fano 排除方向来判定。一个未验证的判定形状的 API 比没有 API 更糟。

### Fixed
- `GaussBottleneck` 现在是一个真正的信道：表征被归一化到单位 RMS（于是 SNR、从而标称容量都有定义），
  噪声在**训练与评估时**都生效（更早的版本只在训练时加噪声，也就是说评估时它根本不是信道），
  `capacity()` 报告 Shannon 界，`forward` 遵循包的 `(Z, idx)` 约定，此时 `idx = None`。
  需要逐维方差界时可用 `normalize="per_dim"` 模式。
- `evaluate` 能容忍不上报离散码的瓶颈（`info = [None]`）：写成 `return self.fc2(z), [idx]` 的模型，
  现在配 `VQBottleneck` 或 `GaussBottleneck` 都能用。
- `TrainMonitor.summary()` 把它给出的量标注为 **nats**（括号里附比特等价值）；更早的版本在自然对数值上
  印的是"bits"。

## 0.5.0 — 2026-09-30

### Added
- `measured_wall(k_list, accs, acc_ref, rel_tol)`：实测墙，即学生保留参照精度 (1 − rel_tol) 的最小 `K`
  —— 部署定尺寸决策应该用的那个数字。
- `looseness(rib, k_wall) = ln(k_wall) / rib`：可证界比墙低多少。
- `preflight_report(..., r_ib=...)` 现在还返回 `k_wall` 与 `looseness`，新增 `practical_wall` 条目，
  并把墙追加到判定字符串里。

- `capacity_lens.manifold`：`decompose_delta`（选择项 + 逼近项，是恒等式，并返回
  `independent_terms_supported=False`，因为独立性已被否证：18 个比较只有 1 个干净）、
  `band_tolerance`、`corrected_gain`（探针测得的收益高估真实收益 4–5 倍）。
- `capacity_lens.represent` 新增 `window_from_trace`（把实测轨迹变成适用窗口）与
  `subset_stationarity`（`rho'` 的对偶）。报告现在会写明默认 100 步窗口的来源，并说明它
  **不是**调用方模型的性质。

### Changed
- `kv_storage_capacity` 从 `CANDIDATE` 改为 `PARTIALLY VERIFIED`：存储层与逐 token 流量机制
  已在联想回忆上验证，同时写明实测边界 —— 该公式是一个乐观地板（常数高 1.5–4×，
  且倍数随序列长度增长）。
- `gauss_capacity` 记为端到端已验证，**并附**可用性边界（一个严格上界，在实测任务上高估训练后的编码器
  实际用到的量约 5×）。

## 更早的版本（0.1 – 0.4）

当时没有保留 changelog。到 0.4.0 时，包里已经含有今天这十个模块：VQ 与高斯瓶颈、容量公式与 min/sum
接线界、两层 `conditional_capacity` 读法、量化与蒸馏筛查、Fisher 诊断、几何探针、带 Fano 反解的
训练/评估胶水，以及 preflight 检查表。
