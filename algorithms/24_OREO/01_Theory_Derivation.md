# 第24章 OREO (Offline Reasoning Optimization)

## 1. 背景 (Background)

**OREO (Offline Reasoning Optimization)** 是 2024 年底提出的一种针对**多步推理**的离线 RL 算法。
针对 DPO 在长链条推理 (Long-Horizon Reasoning) 中"一刀切" (Sample-level) 的弊端，OREO 提出回到 **Soft Bellman Equation**，在 Token 级别进行更细粒度的价值分配。

## 2. 核心痛点 (The Problem)

DPO 的损失函数：
$$ \mathcal{L}_{DPO} = - \log \sigma (\beta \log \frac{\pi}{\pi_{ref}}(y_w) - \beta \log \frac{\pi}{\pi_{ref}}(y_l)) $$
它假设整个序列 $y_w$ 都是好的。但在推理任务中，错误往往只发生在某一步。
DPO 难以向具体的"错误步骤"进行 Credit Assignment。

## 3. OREO 解决方案 (The Solution)

OREO 引入了一个显式的 **Value Head (判别器)** 来估计每一步的 $Q(s, a)$。
目标函数结合了：
1.  **CQL-style MSE**: 让 Value 逼近真实的 Return。
2.  **Policy Optimization**: 仅在 Value 高的路径上进行似然最大化。

$$ \mathcal{L}_{OREO} = \mathcal{L}_{Value} + \mathcal{L}_{Policy}(\text{weighted by } Q) $$

## 4. 意义

OREO 填补了 Offline RL 在 LLM 推理领域的空白，证明了显式建模价值函数 (Value Function) 在复杂推理任务中仍然是必要的。
