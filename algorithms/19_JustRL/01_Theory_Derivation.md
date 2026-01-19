# 第19章：JustRL (极简强化学习配方)

**论文信息**：
- **标题**：LIMA: Less Is More for Alignment
- **关联论文**：Just Ask for Generalization / The False Promise of Imitation Learning
- **年份**：2023-2024
- **状态**：Philosophy / Findings

**前置知识**：SFT、Rejection Sampling

---

## 0. 本章摘要

在经历了 PPO 的复杂实现、DPO 的过拟合风险、GRPO 的大规模计算之后，我们不妨停下来反思一下：**LLM 对齐的本质到底是什么？**

JustRL（这是一个统称，指代 LIMA, Best-of-N SFT 等一系列极简主义工作）提出通过极其简单的**过滤 (Filtering)** 和 **监督微调 (SFT)** 就能达到 90% 以上的 RLHF 效果。

DeepSeek-R1-Zero 的成功也印证了这一点：不需要复杂的 Value Model，不需要 Clip，不需要 GAE，只需要**简单的规则奖励** + **大规模探索**，模型就能涌现出惊人的推理能力。

本章将：
1. 揭示"表面对齐假设" (Superficial Alignment Hypothesis)。
2. 介绍 **Rejection Sampling Fine-Tuning (RFT)** 及其变体。
3. 探讨如何用 1000 个样本实现对齐 (LIMA)。
4. 总结一套工业界最实用的"极简配方"。

---

## 1. 表面对齐假设 (Superficial Alignment Hypothesis)

LIMA 论文提出了一个震耳欲聋的观点：
**LLM 的绝大部分知识和能力是在预训练 (Pre-training) 阶段获得的。对齐 (Alignment) 阶段并没有教会模型新知识，只是教会模型一种特定的"格式"或"风格"来通过图灵测试。**

甚至可以说：**SFT 只是在"激活"模型已有的能力。**

如果这个假设成立，那么我们就不需要海量的 RLHF 数据，只需要少量、高质量、风格统一的数据，就能把模型"调教"好。

---

## 2. Rejection Sampling Fine-Tuning (RFT)

这是 Llama-2 和 Claude 常用的策略，也是 JustRL 的核心手段。

### 2.1 算法流程

1.  **Generate**: 给定一个 Prompt $x$，让当前模型 $\pi$ 生成 $N$ 个回答 $\{y_1, ..., y_N\}$。
    - 注意：需要较高的 Temperature (如 1.0) 来保证多样性。
2.  **Evaluate**: 用 Reward Model (或者 Unit Tests, 或者 GPT-4) 给这 $N$ 个回答打分。
3.  **Filter**: 选出得分最高的那一个（或前 $K$ 个）回答 $y_{best}$。
    - 类似 Best-of-N 采样。
4.  **Train**: 把 $(x, y_{best})$ 当作 SFT 数据，微调模型。

### 2.2 为什么这比 PPO 简单且有效？

- **PPO**: 试图修改 $\pi(y|x)$ 的每一个 Token 的概率，通过梯度的反向传播来"挤压"概率分布。这非常不稳定。
- **RFT**: 直接修改训练数据分布。如果你只给模型看好的数据，模型自然就会模仿好的数据。

DeepSeek-Math 论文证明，RFT（主要用于 Math 领域）在特定条件下等价于 **Expectation-Maximization (EM)** 算法。
- E-step: 采样并评估隐变量 (Reasoning Paths)。
- M-step: 最大化高分路径的对数似然。

---

## 3. LIMA: Less Is More

LIMA 论文展示了：仅使用 **1,000 个**精心人工撰写的 (Prompt, Response) 对进行 SFT，训练出来的 LLaMA-65B 就能击败使用 50,000 个 RLHF 数据的模型。

**JustRL 的 LIMA 配方**：
1.  **多样性 (Diversity)**: Prompt 必须覆盖各种任务类型。
2.  **质量 (Quality)**: Response 必须是完美的，不能有任何瑕疵。
3.  **数量 (Quantity)**: 不需要多，1k 足矣。

**结论**：如果你的 SFT 数据质量足够高，你可能根本不需要 RLHF。RLHF 更多是为了修补 SFT 数据的缺陷（如幻觉、不安全内容）。

---

## 4. 迭代式 RFT (Iterative RFT)

如果我们将 RFT 跑多轮：
Round 1: Base Model $\to$ Generate $\to$ Filter $\to$ SFT $\to$ Model v1
Round 2: Model v1 $\to$ Generate $\to$ Filter $\to$ SFT $\to$ Model v2
...

这被称为 **Expert Iteration**。
DeepSeek-R1 的冷启动数据构建，以及 AlphaGo Zero 的自我对弈，本质上都是这个循环。

**关键点**：这需要一个**强有力的 Verifier**。
- 在数学/代码领域，Verifier 是编译器/答案检查器（完美的）。
- 在通用对话领域，Verifier 是 Reward Model（有噪声的）。
如果 Verifier 有漏洞，迭代 RFT 会迅速导致过拟合（Goodhart's Law）。

---

## 5. JustRL 的工业界实践清单

如果你想快速上线一个垂直领域的 LLM，请遵循以下顺序（奥卡姆剃刀原则）：

1.  **Level 0: Prompt Engineering**
    - 很多时候 Few-shot 就够了。

2.  **Level 1: High-Quality SFT (LIMA)**
    - 人工手写 100-500 条高质量问答。
    - 跑 3-5 个 Epoch。

3.  **Level 2: Rejection Sampling (Best-of-N)**
    - 如果你有评估标准（如代码通过率），让模型生成 100 个解，保留通过的，再 SFT 回去。

4.  **Level 3: DPO**
    - 如果需要拒绝某些特定行为（如"不要说脏话"），DPO 比 SFT 更有效。

5.  **Level 4: PPO / GRPO**
    - 只有当你需要模型进行多步推理探索，或者需要极其精细的 Token 级控制时，才上 PPO。

---

## 6. 本章总结

### 6.1 核心哲学

$$ \text{Optimization} \approx \text{Selection} $$
强化学习本质上就是**尝试** (Exploration) 和 **选择** (Selection)。PPO 是在梯度层面做选择，RFT 是在数据层面做选择。

### 6.2 贡献

1.  **去魅**：RLHF 并没有那么神秘，简单的统计学方法往往更有效。
2.  **数据为王**：算法只能挖掘数据中的上限，无法创造数据中不存在的信息。

---

**下一章预告**：我们将把目光转向 [RLHF 完整流水线](../20_RLHF_Pipeline/01_Theory_Derivation.md)。
