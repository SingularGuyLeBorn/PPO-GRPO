# 第22章 LitePPO (Lightweight Proximal Policy Optimization)

> **"Tricks or Traps? A Deep Dive into RL for LLM Reasoning"**  
> *arXiv:2508.08221, August 2025*  
> **Authors**: Zihe Liu, Jiashun Liu, et al. (Alibaba, HKUST, OpenRLHF)

---

> [!IMPORTANT]
> **LitePPO** 不是一个单一的新算法，而是一个基于 **Occam's Razor (奥卡姆剃刀)** 原则的 PPO 变体。它证明了在 LLM 后训练（特别是推理任务）中，**移除 Critic 网络** 并使用强力的 **优势归一化 (Advantage Normalization)** 不仅能大幅减少显存占用，还能获得比标准 PPO 和 GRPO 更稳定的收敛性能。

## 1. 背景与动机 (Background & Motivation)

### 1.1 大模型 RL 的“不可承受之重”

在 2023-2024 年，PPO (Proximal Policy Optimization) 是 LLM 对齐的黄金标准。然而，随着模型参数从 7B 增长到 70B 甚至 405B，标准 PPO 面临巨大的工程挑战：

1.  **显存双倍 (Memory Doubling)**: 标准 PPO 需要加载 Policy Model, Reference Model, Reward Model, 和 **Critic Model (Value Network)**。其中 Critic Model 通常与 Policy Model 同等大小，导致显存需求翻倍。
2.  **训练不稳 (Instability)**: PPO 对超参数（如 Clipping Epsilon, KL Penalty）极其敏感。
3.  **价值估计困难 (Value Estimation)**: 在长思维链 (CoT) 推理中，准确估计中间状态的 $V(s)$ 极其困难，Critic 往往很难收敛。

### 1.2 "Tricks or Traps?" 论文的发现

2025 年 8 月的这篇论文对 RL4LLM (Reinforcement Learning for LLM Reasoning) 中的各种技巧进行了大规模消融实验，得出了惊人的结论：
*   **Critic 往往是累赘**: 在很多推理任务中，训练一个糟糕的 Critic 不如直接使用简单的 Baseline（如 Batch Mean）。
*   **归一化是关键**: 只要 Advantage 被正确归一化，PPO 的更新就非常鲁棒。
*   **Token 级聚合**: 将 Loss 细化到 Token 级别比 Sentence 级别更有效。

基于这些发现，作者提出了 **LitePPO**。

---

## 2. 理论推导 (Theoretical Derivation)

### 2.1 标准 PPO 回顾

标准 PPO 的目标函数为：

$$ \mathcal{L}^{CLIP}(\theta) = \mathbb{E}_t \left[ \min(r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t) \right] $$

其中 $\hat{A}_t$ 通常由 GAE (Generalized Advantage Estimation) 计算，依赖于 Critic $V_\phi(s)$：
$$ \hat{A}_t = \delta_t + (\gamma \lambda) \delta_{t+1} + \dots $$
$$ \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) $$

### 2.2 LitePPO 的核心改进 1: 去除 Critic (Critic-Free)

LitePPO 放弃了训练参数化的 Value Network $V_\phi(s)$。
取而代之，它使用 **Batch 统计量** 作为动态 Baseline。

对于一个 Batch 中的 $N$ 个轨迹 (Trajectories) $\{ \tau_1, \dots, \tau_N \}$，每个轨迹获得回报 $R_i$。
LitePPO 直接定义优势函数为：

$$ \hat{A}_i = \frac{R_i - \mu_{batch}}{\sigma_{batch} + \delta} $$

其中：
*   $\mu_{batch} = \frac{1}{N} \sum_{j=1}^N R_j$
*   $\sigma_{batch} = \sqrt{\frac{1}{N} \sum_{j=1}^N (R_j - \mu_{batch})^2}$

#### 数学直觉
这种做法等价于认为：**“当前 Batch 的平均表现就是这一步的状态价值 $V(s)$”**。
这在 GRPO (Group Relative Policy Optimization) 中也被使用，但 LitePPO 将其与 PPO 的 Clipping 机制结合，保留了 Trust Region 的安全性。

### 2.3 LitePPO 的核心改进 2: Token-Level Loss Aggregation

在传统的 PPO 实现（如 TRL 库早期版本）中，通常对整个 Sequence 求平均 Loss。
LitePPO 强调 **Token-Level** 的操作。

假设一个回答 $y$ 有 $L$ 个 Token。
传统的做法可能是先算 $\bar{r} = \frac{1}{L} \sum \text{ratio}_t$，再 Clip。
LitePPO 坚持：

$$ \mathcal{L}_{Lite} = \frac{1}{L} \sum_{t=1}^L \min \left( \frac{\pi(y_t|y_{<t})}{\pi_{old}(y_t|y_{<t})} \hat{A}, \text{clip}(\dots) \hat{A} \right) $$

这允许模型在生成的 **每一个 Token** 处都进行细粒度的 Trust Region 检查，防止某几个 Token 的概率突变导致整体 Policy 崩溃。

---

## 3. 算法实现细节 (Algorithm Implementation Details)

### 3.1 伪代码 (Pseudocode)

```python
def lite_ppo_update(policy, batch_prompts, reward_function):
    # 1. Rollout
    with torch.no_grad():
        responses = policy.generate(batch_prompts)
        old_log_probs = policy.log_probs(responses)
        rewards = reward_function(batch_prompts, responses)
    
    # 2. Advantage Calculation (Critic-Free)
    # Group by prompt or just global batch
    mean_R = rewards.mean()
    std_R = rewards.std()
    advantages = (rewards - mean_R) / (std_R + 1e-8)
    
    # Expansion: [Batch] -> [Batch, SeqLen]
    advantages = advantages.unsqueeze(1).expand_as(old_log_probs)
    
    # 3. Optimization Loop
    for _ in range(ppo_epochs):
        new_log_probs = policy(responses)
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # Token-Level Clipping
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1-eps, 1+eps) * advantages
        loss = -torch.min(surr1, surr2).mean()
        
        loss.backward()
        optimizer.step()
```

### 3.2 显存分析 (Memory Efficiency)

| 组件 | 标准 PPO | LitePPO | 节省比例 |
| :--- | :--- | :--- | :--- |
| Policy Model | 1x | 1x | - |
| Ref Model | 1x | 1x (可卸载) | - |
| **Critic Model** | **1x** | **0** | **100%** |
| Optimizer States | 2x (Policy) + 2x (Critic) | 2x (Policy) | 50% |
| **Total VRAM** | **~6x Model Size** | **~4x Model Size** | **~33%** |

对于 70B 模型，这 33% 的节省可能意味着能用更少的节点（如 8x H100 vs 16x H100）进行训练。

---

## 4. 实验效果 (Benchmarks)

根据论文，LitePPO 在 **GSM8K** 和 **MATH** 数据集上表现优异：

*   **vs GRPO**: LitePPO 在处理含有噪声的 Reward 时比 GRPO 更稳健，因为 Clipping 机制限制了单次更新的步长，防止了由错误 Reward 导致的 Policy 剧烈偏移。
*   **vs Standard PPO**: 在达到相同 Pass@1 的前提下，LitePPO 的训练时间减少了 40%（因为没有 Critic 的前向/反向传播）。

## 5. 总结 (Summary)

LitePPO 并不是一个新的魔法，而是对 PPO 的一次 **"去肥增瘦"**。
它告诉我们在 LLM 时代：
1.  **数据归一化 > 网络参数** (Normalization > Parameters)。
2.  **细粒度控制 > 粗粒度平均** (Token-Level > Sample-Level)。

它是目前入门 LLM-RL 最推荐的 Baseline 算法。
