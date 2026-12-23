# 最小闭环 RSI 实验技术报告：面向非平稳持续学习的微观 Harness 自演化系统（Continual Micro-RSI）

## 1. 实验动机与研究定位

当前大模型递归自我改进（RSI）研究普遍面临“外挂套娃”的算力与归因双重壁垒（如 OpenRSI 需 8×H200 规模集群，且串行代际依赖导致低算力团队难以执行严谨消融）。结合**持续学习（Continual Learning）与解耦表征**研究方向，本实验遵循“退而结网、在清晰可证伪的微观沙箱中探究演化机理”的原则，构建了一个零外部依赖、可验证且可严格消融的**最小闭环 RSI 系统（`Continual Micro-RSI`）**，重点验证四大科学问题：
1. 无外部真实锚点的纯自举递归训练是否会触发 **Model Collapse**？
2. 仅依赖有限内部验证集的贪心单线 RSI 是否会诱发 **Goodhart 过拟合**与历史任务遗忘？
3. 融合**诊断批评器、多分支谱系存档、历史回归门控与双阶段代理早停**的闭环框架能否实现真实的跨代泛化跃升并压缩外环验证成本？
4. 在低维通道可分任务中，**基于闭合 EM + 慢速 EMA 原型的槽位架构（`Slot-EM`）**与**显式通道信噪比门控（`ChannelGate`）**各自的适用边界何在？

---

## 2. 最小闭环系统要素说明

### 2.1 优化对象（Optimization Target）

系统状态形式化为 $S_t = (\theta_t, H_t, M_t)$：
- **内环基座模型 $\theta_t$**（[rsi_lab/learner.py](file:///workspaces/curriculum/深度学习/rsi_lab/rsi_lab/learner.py)）：在 4 个序贯非平稳任务 $\mathcal{T}_0 \to \mathcal{T}_3$（共 8 类，含少数类 20% 尾部不平衡、4 维冗余通道与 8 维非平稳漂移干扰通道）上进行解析反向传播梯度更新。支持 `monolithic`（两层 ReLU MLP）与 `slot_em`（样本内闭合 EM 竞争绑定 + 跨任务衰减慢速 EMA 原型）两种表征架构。
- **外环可演化目标——可执行 Python Harness 程序 $H_t$**（[rsi_lab/harness.py](file:///workspaces/curriculum/深度学习/rsi_lab/rsi_lab/harness.py)）：外环并非只调节一两个标量，而是直接重写并优化经过 `ast.parse` 白名单安全校验的 **4 个可执行 Python 策略函数**及 17 个耦合调度参数：
  1. `channel_gate_policy(snr_list, drift_list, params)`：基于通道信噪比与跨任务漂移统计执行噪声/冗余通道过滤（`identity` $\to$ `snr_threshold` $\to$ `snr_drift_softgate`）；
  2. `pseudo_filter_policy(probs, entropy, margin, class_counts, params)`：在无标签数据流阶段动态决定伪标签接纳阈值与少数类保护加权（`accept_all` / `conf_threshold` $\to$ `margin_class_balanced`）；
  3. `continual_update_policy(task_idx, grad_norm, val_drift, eff_rank, params)`：依据当前梯度范数、验证漂移与表征有效秩动态调节 EWC 弹性权重惩罚 $\lambda_{\mathrm{ewc}}$、经验回放比例与 CBP 低效用单元刷新率；
  4. `proxy_gate_policy(prefix_acc, prefix_tail, prefix_bwt, params)`：元级早停门控策略，用于裁决候选 Harness 是否值得消耗全量多随机种子评估算力。

所有演化产生的最优 Harness 均可直接导出为人类可审计、可独立运行的 Python 源码（参见 [results/best_harness_evolved.py](file:///workspaces/curriculum/深度学习/rsi_lab/results/best_harness_evolved.py)）。

### 2.2 反馈机制（Feedback & Verification Mechanism）

为杜绝“既当运动员又当裁判”的自我确认幻觉，环境（[rsi_lab/env.py](file:///workspaces/curriculum/深度学习/rsi_lab/rsi_lab/env.py)）强制实行**四重数据隔离**：
- `labeled_train`（每任务 24 样本）+ `unlabeled_train`（每任务 48 样本，含尾部不平衡）：驱动内环学习与流式伪标签自训练；
- `search_val`（每任务仅 18 样本，多随机种子 $\{11, 22\}$）：专供外环 RSI 搜索阶段计算多目标效用函数：
  $$U_{\mathrm{search}}(H) = 0.48\,\overline{\mathrm{Acc}} + 0.24\,\overline{\mathrm{TailRec}} + 0.18\,\max(0, 1 + \overline{\mathrm{BWT}}) + 0.10\,\min\!\left(1, \frac{\overline{\mathrm{EffRank}}}{5}\right) - 0.20\,\sigma_{\mathrm{Acc}}$$
- `holdout_test`（每任务 60 样本，4 个全新种子 $\{101, 102, 103, 104\}$）：**外环搜索全过程不可见**，用于客观检验真实泛化精度、后向迁移率（BWT）与少数类尾部召回（Tail Recall）；
- `ood_test`（每任务 50 样本，噪声放大且漂移符号反转）：专用于检验模型是否真正习得因果语义特征，还是仅过拟合了虚假任务偏置。

### 2.3 迭代策略（Iterative Self-Improvement Strategy）

外环演化引擎（[rsi_lab/rsi_engine.py](file:///workspaces/curriculum/深度学习/rsi_lab/rsi_lab/rsi_engine.py)）执行 6 代（每代 4 个候选）闭环自改进：
1. **诊断批评器（Diagnostic Critic）**：剖析父代运行轨迹的信噪比选择性、尾部召回率、BWT 与有效秩，自动输出结构化瓶颈标签（`NOISY_CHANNEL`、`TAIL_COLLAPSE`、`ENTANGLED_ARCH`、`FORGETTING`、`PLASTICITY_LOSS`）；
2. **类型化程序演化算子**：参照 OpenRSI 与 DGM 范式，依据诊断标签分派定向算子（`Improve_ChannelGate`、`DebugGuard_AntiCollapse`、`Improve_Arch_SlotEM`、`Improve_ContinualGuard`、`Improve_Plasticity`、`Crossover`、`MetaProxy_Tune`）；
3. **双阶段流内代理早停（Two-Stage Proxy Early-Stopping）**：阶段一在首个搜索种子完成任务 $\mathcal{T}_0\text{--}\mathcal{T}_1$ 后即调用 `proxy_gate_policy` 检查前缀精度与前缀 BWT（`prefix_bwt >= -0.35`），淘汰直接剪枝（仅耗 2/8 评估单元）；阶段二在首个种子全 4 任务完成后若精度或 BWT 明显落后当前最优（`< 0.90 * best_acc` 或 `< best_bwt - 0.10`），则跳过其余种子（仅耗 4/8 单元）；
4. **历史回归与防坍缩门控（Historical Regression Gate）**：对拟入库候选施加三项硬约束——BWT 不得低于安全底线、尾部召回率不得显著回退、且禁止出现“低熵低尾召回”的过自信坍缩；
5. **DGM 风格多分支谱系存档**：维护最多 6 个高优多样性祖先，以质量平方加权采样父代并支持交叉重组，避免单线贪心陷入局部最优；并随存档成熟动态抬升 `proxy_threshold` 实现元级剪枝加速。

---

## 3. 实验结果与对比分析

### 3.1 主实验与消融对比（全部基于未见 4 种子测试集实测）

| 实验方案 | Search Val Acc | Held-Out Acc ($\uparrow$) | Held-Out BWT ($\uparrow$) | Tail Recall ($\uparrow$) | OOD Acc ($\uparrow$) | 评估单元 (实际/无代理) | 剪枝/门控拒收/入库 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `StaticBaseline` ($H_0$) | 35.42% | 39.48% | -0.7986 | 38.75% | 36.12% | 16 / 16 | 0 / 0 / 0 |
| `GreedySingleLineRSI` | **100.00%** | 90.00% | -0.1208 | 81.88% | 66.38% | 76 / 76 | 0 / 0 / 0 |
| **`ContinualMicroRSI`** | **100.00%** | **97.81%** | **-0.0278** | **96.88%** | **94.12%** | **170 / 200** | **7 / 5 / 9** |
| `Ablation_NoSlotEM` | 100.00% | 97.92% | -0.0264 | 97.29% | 95.25% | 194 / 200 | 1 / 1 / 18 |
| `Ablation_NoRegressionGate` | 100.00% | 97.60% | -0.0292 | 97.08% | 93.38% | 162 / 200 | 9 / 0 / 10 |
| `Ablation_NoArchive` | 99.31% | 97.50% | -0.0292 | 96.25% | 94.38% | 194 / 200 | 1 / 16 / 5 |
| `Ablation_NoProxy` | 100.00% | 97.81% | -0.0278 | 96.88% | 94.12% | 200 / 200 | 0 / 11 / 9 |

### 3.2 关键现象与机制验证

1. **真实跨代自主改进轨迹**：`ContinualMicroRSI` 与 `StaticBaseline`、`GreedySingleLineRSI` 从**完全相同的弱初始种子 $H_0$**（Held-Out Acc = `39.48%`，BWT = `-0.7986`，OOD Acc = `36.12%`）出发，在无任何人工调参干预下：
   - **Gen 1**：诊断批评器识别出严重遗忘与伪标签漂移，先后接受 `Improve_ContinualGuard`（开启 EWC + Replay）与 `DebugGuard_AntiCollapse`（切换为 `margin_class_balanced` + `anchor_mix`），Held-Out Acc 跃升至 **`95.52%`**，BWT 修复至 **`-0.0486`**，Tail Recall 达 **`92.71%`**；
   - **Gen 2**：识别出 `NOISY_CHANNEL` 瓶颈并接受 `Improve_ChannelGate`（启用 `snr_threshold` 过滤漂移干扰通道），OOD Acc 由 `69.12%` 飙升至 **`93.75%`**（+24.63 pp），Held-Out Acc 达 **`98.02%`**；
   - **Gen 5**：通过 `Crossover` 融合最优策略参数，Search Utility 达 **`1.0000`**，OOD Acc 进一步提升至 **`94.12%`**（Held-Out Acc = `97.81%`）。
2. **Goodhart 过拟合与虚假关联陷阱（`GreedySingleLineRSI`）**：单线贪心在单种子有限 `search_val` 上同样跑出了 `100.00%` 的表面满分，但由于缺少通道信噪比过滤与多种子回归门控，它保留了 `identity` 通道策略并拟合了漂移噪声特征，导致未见 `holdout_test` 退化至 `90.00%`（BWT = `-0.1208`），而在噪声漂移反转的 `ood_test` 上更是暴跌至 **`66.38%`**，比 `ContinualMicroRSI` 低 **27.74 个百分点**。
3. **无锚点递归自训练的模型坍缩（`NaiveSelfTrainRSI`）**：
   - Gen 0 $\to$ Gen 8 的预测香农熵单调暴跌：**`0.4132` $\to$ `0.1418` $\to$ `0.1040` $\to$ `0.0900` $\to$ `0.0718`**（下降 **82.6%**）；
   - Held-Out Acc 在首轮自噬后从 `42.92%` 跌至 `36.67%` 并长期停滞于 `39.58%`，少数类 Tail Recall 从 `60.83%` 跌至 `48.33%`（Gen 1）/ `54.17%`（Gen 8），定量复现了 Shumailov 等人（2024）揭示的“尾部模式丢失与过自信坍缩”。
4. **双阶段代理早停的算力压缩**：对比 `ContinualMicroRSI` 与 `Ablation_NoProxy`，代理早停精准剪枝 7 个劣质候选（多为长程遗忘型候选在单种子探测即被截断），将评估任务单元从 `200` 降至 `170`（**节省 15.0% 算力与耗时**，`48.42s` $\to$ `41.15s`），且最终 Held-Out 与 OOD 性能**零损失**。

---

## 4. 局限性与深度批判分析（真实负向/边界发现）

1. **`Slot-EM` 在低维通道可分基准上未胜出 `Monolithic + ChannelGate`**：实验记录显示，`Improve_Arch_SlotEM` 在修复了 `Wg` 精确 Fisher 保护与跨任务衰减慢 EMA 动量后，独立收敛至 `92.36%`（`search_val` BWT = `-0.0833`），但仍被门控与效用函数淘汰（`ContinualMicroRSI` 最终选择了 `monolithic + snr_threshold` 达到 `97.81%`）。原因有二：其一，本微域基准仅有 24 维且噪声通道位于固定离散维 `[16:24]`，显式 `snr_threshold` 门控在特征输入端即已将其物理剥离，大幅削弱了表征纠缠的破坏力；其二，`Slot-EM` 的 `tanh` 组投影与 $T=3$ 轮竞争绑定在固定 14 个 epoch 的短预算下收敛略慢于两层 ReLU 前馈。这印证了一个关键工程边界：**只有当干扰信息与语义对象在空间像素/高维隐空间中高度交叠、无法通过简单通道索引过滤时（如真实视觉场景理解与分割），对象中心槽位绑定才能兑现结构性优势。**
2. **静态模板库算子 vs. 开放式自由代码合成**：出于离线安全与无 API 复现约束，当前外环变异从 AST 白名单校验的策略模板池与参数空间组合演化，尚未实现开放式自由语法树（arbitrary AST）新算法的从零发明。
3. **搜索在 Gen 5 后进入饱和停滞（Bounded RSI Plateau）**：从 Gen 5 起 `SearchUtil` 达到 `1.0000` 后演化停滞，同样印证了文献与笔记中所指出的“有界自改进边际递减效应”——当有限微域验证集饱和时，缺乏更难的课程生成（如 AZR 式任务提议器）将限制持续进化上限。
