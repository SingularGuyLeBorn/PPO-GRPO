# 第24章 OREO (Offline Reasoning Optimization)

> **"OREO: An Offline Reinforcement Learning Method for Enhancing LLM Multi-Step Reasoning"**  
> *arXiv:2412.16145, December 2024*  
> **Authors**: Huaijie Wang, et al.

---

> [!IMPORTANT]
> **OREO** 是 Offline RL 在 LLM 推理领域的集大成者。
> 与 DPO 不同，OREO 不满足于 "Preference"（偏好）这种模糊的信号，而是坚持回归到 RL 的基石——**Value Function (价值函数)**。
> 它试图回答一个核心问题：**在一个包含错误步骤的长推理链中，到底哪一步开始了错误？** (When did things go wrong?)

## 1. 深度解析：DPO 的结构性缺陷 (Structural Defect of DPO)

在第 7 章中我们学过，DPO 将 RL 问题转化为一个分类问题。
对于推理任务，假设有两个回答：
*   $y_w$: 正确答案 (长度 100 tokens)
*   $y_l$: 错误答案 (长度 100 tokens)

DPO 的梯度即使在 token 级别展开，本质上也是：**增加 $y_w$ 所有 token 的概率，降低 $y_l$ 所有 token 的概率。**

### 1.1 "The Good, The Bad, and The Ugly"
但在数学推理中，错误往往是**点状**的。
$y_l$ 可能由以下部分组成：
1.  Step 1-40: 完美的逻辑推导 (The Good)。
2.  Step 41: 计算 $3 \times 7 = 24$ (The Bad)。
3.  Step 42-100: 基于错误的正确推导，导致错误结果 (The Ugly)。

如果使用 DPO 强行抑制 $y_l$，模型会感到困惑：*"我前 40 步明明是对的，为什么要惩罚我？"*
这会导致 **Catastrophic Forgetting (灾难性遗忘)**，模型变得不敢进行长逻辑推导。

---

## 2. OREO 的数学原理 (Mathematical Principles)

OREO 引入了一个 **Token-level Critic** $V_\phi(s)$ 来解决 Credit Assignment 问题。

### 2.1 目标：寻找最优解的支撑集 (Support of Optimal Policy)
根据最大熵 RL 理论，最优策略 $\pi^*$ 的形式为：
$$ \pi^*(a|s) \propto \mu(a|s) \exp(Q^*(s,a)/\alpha) $$
其中 $\mu$ 是行为策略 (Behavior Policy)，在 Offline RL 中通常就是生成数据的策略。

我们不直接训练 Policy 去逼近这个公式（因为分母归一化项难算），而是采用 **I-Projection (Information Projection)** 的思路。
这导出了 **AWR (Advantage Weighted Regression)** 形式的更新规则：

$$ \mathcal{L}_{Actor}(\theta) = - \mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ \exp\left(\frac{Q(s,a) - V(s)}{\alpha}\right) \log \pi_\theta(a|s) \right] $$

### 2.2 价值学习：去伪存真 (Value Learning)
Critic 的训练目标是 MSE：
$$ \mathcal{L}_{Critic}(\phi) = \mathbb{E} \left[ (V_\phi(s_t) - G_t)^2 \right] $$
其中 $G_t$ 是从 $t$ 时刻开始的实际回报。

关键点在于：**对于那个第 41 步出错的 $y_l$**：
*   $V(s_0) \dots V(s_{40})$：由于它们也出现在由于正确轨迹中（或者看起来像正确的），Critic 会预测较高的 Value。
*   $V(s_{41})$：这是导致 Return 归零的关键转折点，Critic 会预测极低的 Value。

因此，在 Actor 更新时的权重 $w = \exp(V)$：
*   Step 1-40: 权重高 $\rightarrow$ 模仿。
*   Step 41: 权重低 $\rightarrow$ 忽略。

这样，OREO 成功地从"垃圾"数据中提取出了"黄金"片段。

---

## 3. 实现细节与技巧 (Implementation Nuances)

### 3.1 离散与连续的桥梁 (The Discrete-Continuous Bridge)
在 LLM 中，状态 $s$ 是 Context Embedding。
OREO 的 Value Head 通常是一个简单的 MLP：
```python
class ValueHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
```
这就足够了。不需要复杂的 Transformer 结构，因为 Base Model 本身已经提取了很好的特征。

### 3.2 离线数据集的构建 (Dataset Construction)
OREO 高度依赖数据集的质量。最佳实践是：
1.  对同一个 Prompt 采样 $K$ 个回答 (e.g., $K=64$)。
2.  用 Verifier 标注这 $K$ 个回答的 $0/1$ 奖励。
3.  混合正负样本。
如果只有正样本，OREO 退化为 SFT。如果只有负样本，OREO 学不到任何东西。**混合 (Diversity)** 是关键。

---

## 4. 架构图解 (Architecture Diagram)

(修复了旧版本 Mermaid 语法问题，并增加了细节)

```mermaid
graph TD
    subgraph Dataset ["Offline Dataset (Mixed)"]
        Traj["Trajectory: s_1, a_1, r_1 ..."]
    end
    
    Traj --> V_Learn["Value Learning"]
    V_Learn -->|"Minimize MSE(V, Return)"| V_Net["Token-level Critic V(s)"]
    
    Traj --> Weight_Calc["Weight Calculation"]
    V_Net -->|"Provide V(s)"| Weight_Calc
    
    Weight_Calc -->|"w = exp(V / alpha)"| Filter["Soft Filtering"]
    Filter -->|"High Value Steps"| Policy_Update["Policy Optimization (Weighted BC)"]
    Filter -.->|"Low Value Steps"| Trash["Ignored"]
    
    style V_Learn fill:#e8f5e9,stroke:#2e7d32
    style Policy_Update fill:#fff3e0,stroke:#ef6c00
    style Trash fill:#eeeeee,stroke:#9e9e9e,stroke-dasharray: 5 5
```

## 5. 总结 (Summary)

OREO 是 **System 2 推理优化** 的一把手术刀。
它不像 SFT 那样"全盘接收"，也不像 DPO 那样"全盘否定"。
它利用 Value Function 进行精确的外科手术，切除推理链中的病灶（错误步骤），保留健康的组织（正确逻辑）。
对于拥有大量历史失败尝试日志的团队来说，OREO 是**变废为宝**的神器。
