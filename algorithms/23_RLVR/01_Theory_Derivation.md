# 第23章 RLVR 与 DeepSeek-R1: 推理能力的暴力美学

> **"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"**  
> *arXiv:2501.12948* | **Authors**: DeepSeek-AI Team

---

> [!IMPORTANT]
> **RLVR (Reinforcement Learning from Verifiable Rewards)** 是 DeepSeek-R1 的精髓。
> 它终结了"必须依靠高质量 SFT 数据才能教出推理模型"的迷信。
> 通过引入 **准确性奖励 (Accuracy)** 和 **格式奖励 (Format)**，R1 证明了纯粹的 RL 可以在没有任何人类引导的情况下，自发涌现出回溯、自我怀疑和逻辑分支等复杂的思考模式。

## 1. 训练范式的四阶段演进 (The 4-Stage Pipeline)

DeepSeek R1 的成功并非一蹴而就，而是一次严密的四阶段闭环。

### 第一阶段：冷启动 SFT (Cold Start)
为了解决 R1-Zero 在早期训练中输出可读性（Language Mixing/Chaos）极低的问题，官方先用了 **数千条** 高质量、长思维链的数据进行微调。
*   **目标**: 告诉模型什么是 `<think>` 标签，什么是清晰的步骤，什么是最终答案。
*   **结果**: 获得一个能够稳定输出格式、具备初步解题勇气的模型。

### 第二阶段：大规模推理 RL (Reasoning RL)
这是核心。在数万道数学和代码题上进行 RL。
*   **核心算法**: GRPO。
*   **奖励器**: 完全摒弃 Reward Model (Neural)，改用 **Rule-based Verifier**。
    *   **判定 1**: 答案正则提取后与题目真值比较 ($r_{acc}$)。
    *   **判定 2**: `<think>` 内容的完整性与 `<answer>` 的闭合性 ($r_{fmt}$)。

### 第三阶段：拒绝采样与再微调 (Rejection Sampling & Fine-tuning)
当第二阶段的 RL 完成后，模型已经变得极其强大。
研究人员用这个 RL 后的模型在更广的数据集（不仅仅是推理，还包括写作、百科、对话）上生成回复。
*   **过滤**: 只保留那些逻辑正确、可读性极高、价值观对齐的样本。
*   **微调**: 用这些由模型生成的“黄金样本”再次微调。这就是 **"模型自举" (Self-Improvement)**。

### 第四阶段：通用全场景 RL (General RLHF)
最后一步。通过传统的 RLHF（偏好对齐）让模型变得更礼貌、更安全、更符合人类交互习惯。

---

## 2. 深度剖析：验证回路与奖励函数 (The Verifier Loop)

### 2.1 规则奖励的抗性 (Robustness of Rule-based Rewards)
在传统的训练中，Neural Reward Model 很容易被 **Reward Hacking**（即模型发现一串乱码能拿高分）。
但在 RLVR 中：
$$ R_{total} = \mathbb{1}_{\text{acc}} + \lambda \cdot \mathbb{1}_{\text{fmt}} $$
由于 $\mathbb{1}_{\text{acc}}$ 是通过 Python 判题脚本或数值对比得出的，模型**无法作弊**。它必须算出正确的数，或者通过所有的单元测试。

### 2.2 顿悟时刻的数学解释 (Phase Transition)

为什么会在某一个时刻突然学会思考？
从信息论的角度看：
早期，所有采样都在高熵区乱撞，回馈几乎全是 0。
当某次由于概率扰动产生了部分正确逻辑且最终蒙对答案时，梯度会极大地强化这次路径。
因为推理任务具有 **"正确路径唯一，错误路径发散"** 的特性，一旦正确方向被捕捉，它会迅速压制所有噪声方向，形成正反馈。

---

## 3. 推理搜索树的涌现 (Emergence of Reasoning Search)

DeepSeek R1 展现出的“自我纠错”在数学上可以理解为模型在单序列生成中模拟了 **MCTS (Monte Carlo Tree Search)**。

```mermaid
graph TD
    S0((Start)) --> S1(Step 1: Attempt Logic A)
    S1 --> S2{Self-evaluate: Logic A correct?}
    S2 -- No --> S3(Step 2: Backtrack, Try Logic B)
    S2 -- Yes --> S4(Step 3: Continue Logic A)
    S3 --> S5((Correct Answer))
    S4 --> S5
    
    style S3 fill:#ffecb3,stroke:#ffab00
    style S2 fill:#e1f5fe,stroke:#01579b
```

这种能力并非通过搜索算法注入，而是通过 RL 奖励长距离一致性，诱导模型将搜索逻辑编码进了预测下一个 token 的权重分布中。

---

## 4. 实验结论：超越 OpenAI o1-mini

在 AIME 2024 等高难度测试中，DeepSeek R1 通过 RL 获得了 **79.8%** 的准确率，不仅在同参数规模下无敌，甚至在多个维度上叫板 o1。
最重要的发现是：**推理能力具有极强的 Scaling Law**。
*   在 RL 过程中投入的计算量（训练时长）越多，模型生成的 `<think>` 就越细致，解题率就越高。
*   这正式确立了 **Training-time Compute** 的核心地位。

---

## 5. 通往 AGI 的启示

DeepSeek R1 告诉我们，未来的 AGI 模型可能不再需要昂贵的人工标注。
我们只需要构建两样东西：
1.  一个能给出确定性对错的环境（Verifier）。
2.  一个能持续从失败中总结经验的算法（RLVR）。

**"只要规则确定，AI 就能在虚构中进化出真理。"**
这就是 RLVR 给物理世界带来的最大震憾。
