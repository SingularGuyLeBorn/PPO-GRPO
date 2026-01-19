# 第24章 OREO: 离线推理优化的“精密解析”与信用分配算法

> **"OREO (Offline REasoning Optimization): An Offline Reinforcement Learning Method for Enhancing LLM Multi-Step Reasoning"**  
> *arXiv:2412.16145* | **Authors**: Huaijie Wang, et al.

---

> [!IMPORTANT]
> **OREO** 代表了离线强化学习 (Offline RL) 在 LLM 推理场景下的最高水准。
> 它的核心洞察是：**推理是一个多步决策过程 (Sequential Decision Making)。数据中的每一条失败轨迹不代表每一个步骤都是失败的。**
> OREO 像一把细密的手术刀，在杂乱无章的离线数据中识别出那些导向成功的“逻辑基因”，并抛弃那些导致最终崩盘的“致病 Token”。

## 1. 深度动机：DPO 的“短路”现象

在大模型对齐中，DPO (Direct Preference Optimization) 是当前的统治级算法。然而在 **多步推理 (Multi-step Reasoning)** 任务中，DPO 表现出了明显的疲态。

### 1.1 全局奖励的诅咒 (The Curse of Global Rewards)
假设一个模型正在推导费马大定理的一个特例：
1.  **Step 1-90**: 严谨、精妙的代数代换。
2.  **Step 91**: 粗心地将 $2+3$ 算成了 $6$。
3.  **Step 92-100**: 基于错误的结果得出了错误的结论。

**DPO 的做法**: 看到最终结果为 Reject，于是**减弱这 100 个 Token 的出现概率**。
**后果**: 模型那 90% 精妙的推导被无辜地“株连”了。长此以往，模型变得保守、不敢进行长距离逻辑推导（Alignemnt Tax）。

### 1.2 OREO 的使命
OREO 旨在识别并拯救这类样本。它不仅看“终点对不对”，还要问“哪一步开始不对”。

---

## 2. 数学框架：Token 级信用分配 (Token-level Credit Assignment)

OREO 将推理过程建模为一个由确定性状态转移构成的 MDP。

### 2.1 状态与动作的定义
*   **状态 $s_t$**: 当前已生成的上下文（包括 Prompt 和已产生的推理步骤）。
*   **动作 $a_t$**: 模型预测出的下一个 Token。
*   **轨迹回报 $R$**: 该条完整轨迹的最终对错分数 (0 或 1)。

### 2.2 价值函数学习 (The Critic Learning)
OREO 训练一个显式的能够预测“未来回报”的 Token 级价值函数 $V_\phi(s_t)$。
其训练目标是 **软贝尔曼误差（Soft Bellman Error）** 的最小化：

$$ \min_\phi \mathbb{E}_{\tau \sim \mathcal{D}} \left[ \sum_{t=1}^L \left( V_\phi(s_t) - G_t \right)^2 \right] $$

其中 $G_t$ 是从 $t$ 时刻开始的实际回报。
*   对于正确样本：$G_t = 1$。
*   对于错误样本：$G_t = 0$。

**关键洞察**: 
对于前面的例子，如果在数据集中，$s_1 \dots s_{90}$ 也出现在了其他正确的推导中，Critic 函数 $V_\phi$ 会通过海量数据的拟合，在 $t=1 \dots 90$ 处输出**接近 1** 的价值。只有在 $t=91$（算错的那一步）及其之后，$V_\phi$ 才会剧烈下跌。

### 2.3 基于 AWR 的策略提升 (Policy Up-sampling)
我们不使用强化学习的随机梯度，而是使用 **加权行为克隆 (Weighted BC)**：

$$ \mathcal{L}_{policy}(\theta) = - \mathbb{E}_{(s,a) \sim \mathcal{D}} \left[ \omega(s,a) \cdot \log \pi_\theta(a|s) \right] $$

权重系数 $\omega(s,a)$ 被精心设计为：
$$ \omega(s,a) = \exp \left( \frac{V_\phi(s) - \bar{V}}{\alpha} \right) $$

*   **如果 $V_\phi(s)$ 很大** (逻辑正确步)：权重指数级增加 $\rightarrow$ 模型大力模仿。
*   **如果 $V_\phi(s)$ 很小** (逻辑错误步)：权重趋于 0 $\rightarrow$ 模型忽略此步骤。

---

## 3. 实现秘籍：从公式到 CUDA

### 3.1 价值网络的双层建模
为了确保稳定性，OREO 采用了双层架构：
1.  **Frozen Backbone**: 使用 Policy 模型的中间层 Embedding 进行特征提取。
2.  **Lightweight MLP Head**: 只训练几百万个参数的线性层。这保证了 Value 估计不会反向污染 Policy 的基础语言语义。

### 3.2 离线数据的黄金比例
OREO 的表现极大程度取决于离线数据集中“坏数据”的丰富度。
*   **多样化的失败**: 如果数据集中充满了各种各样的逻辑失误，Critic 就能学会精确识别特定类型的错误（如符号错误、逻辑跳跃等）。
*   **混合比例建议**: 40% 精益 SFT 数据 + 60% 各类失败尝试。

---

## 4. OREO 的性能雷达图 (Performance Radar)

| 维度 | 表现 | 备注 |
| :--- | :--- | :--- |
| **逻辑严密性** | ⭐⭐⭐⭐⭐ | 极大减少了推理链中间断裂的问题 |
| **数据利用率** | ⭐⭐⭐⭐⭐ | 能够利用 100% 的生成历史（包括废料） |
| **训练稳定性** | ⭐⭐⭐⭐ | 相比在线 PPO，无训练崩溃风险 |
| **推理速度** | ⭐⭐⭐⭐⭐ | 训练出的 Policy 模型无额外推理开销 |

---

## 5. 架构图解：OREO 的“知识清洗”流程

```mermaid
graph TD
    subgraph RawData ["Offline Data Cloud"]
        D1["Trace A (Acc=1.0)"]
        D2["Trace B (Acc=0.0)"]
        D3["Trace C (Acc=0.0)"]
    end
    
    RawData --> Critic_Train["Critic Training"]
    Critic_Train -->|"MSE Fitting"| V_Net["Token Critic V(s)"]
    
    subgraph Selection ["Value-based Filtering"]
        V_Net -->|"Score s20 of B: 0.9"| Keep["Keep & Weighted BC"]
        V_Net -->|"Score s91 of B: 0.1"| Drop["Discard Step"]
    end
    
    D2 --> Selection
    Keep --> Actor["Optimized Policy Model"]
    
    style Selection fill:#f3e5f5,stroke:#7b1fa2
    style V_Net fill:#e1f5fe,stroke:#0288d1
    style Actor fill:#fff3e0,stroke:#e65100
```

---

## 6. 结语：Offline RL 的复兴

OREO 告诉我们，强化学习的本质在于 **Evaluation (评估)**。
如果我们能在大规模离线历史中，通过价值函数学习到“什么是好，什么是坏”，那么剩下的只是简单的模仿学习。
它是通往 **World Model (世界模型)** 的重要阶梯——模型首先要学会在符号世界里分辨是非。
