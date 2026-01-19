# 第22章 LitePPO (Lightweight PPO)

## 1. 背景 (Background)

随着 LLM 的参数量爆炸（70B+），标准的 PPO 变得极其昂贵。
**LitePPO** (源自 2024-2025 "Tricks or Traps" 等论文) 是一系列旨在简化 PPO 计算图、通过各种 Normalization 技巧由繁入简的算法合集。

其核心思想是：**PPO 的核心不在于复杂的 Critic 网络，而在于优势 (Advantage) 的估计与归一化。**

## 2. 核心公式 (Core Formulas)

### 2.1 优势归一化 (Advantage Normalization)
与 Batch Norm 类似，我们在 Batch 维度对优势进行标准化，这已被证明是 PPO 能否收敛的关键。

$$ A_{norm} = \frac{A - \mu(A)}{\sigma(A) + \epsilon} $$

在 LitePPO 中，这种归一化甚至可以替代复杂的价值网络 (Critic)。我们可以简单的使用移动平均奖励作为 Baseline。

### 2.2 Token-Level Clipping
标准 PPO 通常在 Sample (Sentence) 级别计算 Loss。LitePPO 强调在 Token 级别进行更细粒度的控制。

$$ L^{CLIP}(\theta) = \mathbb{E} \left[ \min(r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t) \right] $$

## 3. 算法流程 (Algorithm Flow)

1.  **Rollout**: 模型生成一批文本，并计算 Token 级的 LogProbs。
2.  **Reward**: 使用 Reward Model 打分。
3.  **Advantage**: 计算 $A_t = R - V(s_t)$。如果没有 Critic，则 $A_t = R - \text{Mean}(R)$。
4.  **Normalize**: 对 $A_t$ 进行强力归一化。
5.  **Update**: 执行 PPO Clipping Update。
