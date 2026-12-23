# Micro-RSI Lab (`rsi_lab`)

面向**非平稳持续学习**的轻量级、可验证、可复现**递归自我改进（Recursive Self-Improvement, RSI）**最小闭环实验仓库。

## 核心特点

1. **零外部依赖、单机 CPU 可一键复现**：纯 Python 3 标准库实现（含完整前向传播、解析反向传播、对角 Fisher 信息矩阵、保护性真实锚点回放、闭合 EM 槽位路由与慢速 EMA 原型演化），无需 GPU 或外部大模型 API，4 分钟内跑完全套主实验与 4 组消融。
2. **可执行 Python Harness 自我重写与 AST 安全沙盒**：优化对象为包含 4 个核心决策策略函数（`channel_gate_policy`、`pseudo_filter_policy`、`continual_update_policy`、`proxy_gate_policy`）的可执行 Python 策略源码与超参数组合；所有演化候选必须通过 `ast.parse` 白名单安全校验并导出为独立可读源码（见 `results/best_harness_evolved.py`）。
3. **严格三分割与 OOD 压力测试**：严格隔离 `search_val`（外环搜索反馈集）、`holdout_test`（4 种子未见保持集）与 `ood_test`（高噪声+反转漂移分布外测试集），定量暴露无约束自训练的**模型坍缩（Model Collapse）**与单线贪心的 **Goodhart 验证集过拟合**。
4. **结合持续学习前沿机制**：实现“**诊断批评器（Diagnostic Critic）+ 类型化演化算子 + DGM 风格多分支谱系存档 + 双阶段代理早停（Two-Stage Proxy Early-Stopping）+ 历史回归门控**”。

## 目录结构

```text
rsi_lab/
├── README.md
├── EXPERIMENT_REPORT.md        # 第二部分独立技术报告（优化对象/反馈/策略/结果/局限性）
├── run_experiments.py          # 主实验与 4 组消融一键运行脚本
├── rsi_lab/
│   ├── __init__.py
│   ├── env.py                  # 4 任务非平稳多通道持续学习基准环境
│   ├── harness.py              # 可执行 Python Harness 表示与 AST 安全沙盒
│   ├── learner.py              # 持续学习基座引擎（Monolithic MLP / Slot-EM-EMA）
│   └── rsi_engine.py           # 4 类演化策略与诊断批评/存档/门控/代理早停引擎
└── results/
    ├── metrics_summary.json    # 实验与消融完整 JSON 数值日志
    └── best_harness_evolved.py # 自动演化出的最优 Harness 可执行 Python 源码
```

## 快速复现

在 `深度学习/rsi_lab/` 目录下直接运行主实验脚本（约 4 分钟，结果写入 `results/`）：

```bash
python3 run_experiments.py
```

## 实测核心结果摘要（4 种子 `holdout_test` 与 `ood_test`）

| 策略 / 消融方案 | Held-Out Acc | Held-Out BWT | Tail Recall | OOD Acc | 评估单元 (实际/无代理) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `StaticBaseline` ($H_0$) | 39.48% | -0.7986 | 38.75% | 36.12% | 16 / 16 |
| `GreedySingleLineRSI` | 90.00% | -0.1208 | 81.88% | 66.38% | 76 / 76 |
| **`ContinualMicroRSI` (本文)** | **97.81%** | **-0.0278** | **96.88%** | **94.12%** | **170 / 200 (-15%)** |
| `Ablation_NoSlotEM` | 97.92% | -0.0264 | 97.29% | 95.25% | 194 / 200 |
| `Ablation_NoRegressionGate` | 97.60% | -0.0292 | 97.08% | 93.38% | 162 / 200 |
| `Ablation_NoArchive` | 97.50% | -0.0292 | 96.25% | 94.38% | 194 / 200 |
| `Ablation_NoProxy` | 97.81% | -0.0278 | 96.88% | 94.12% | 200 / 200 |

- **模型坍缩验证**：`NaiveSelfTrainRSI` 在无锚点自循环中，预测熵从 `0.4132` 剧烈坍缩至 `0.0718`（-82.6%），尾部少数类召回从 `60.83%` 跌至 `48.33%`（Gen 1）/ `54.17%`（Gen 8）。
- **Goodhart 过拟合验证**：`GreedySingleLineRSI` 在有限 `search_val` 上达到 `100.00%`，但未见 OOD 准确率骤降至 `66.38%`（比 `ContinualMicroRSI` 低 **27.74 个百分点**）。
