# 第23章 RLVR (Reinforcement Learning from Verifiable Rewards)

> **"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"**  
> *arXiv:2501.12948, January 2025*  
> **Authors**: DeepSeek AI Team

---

> [!IMPORTANT]
> **RLVR** 代表了 LLM 训练范式的一次重大转移。它不再依赖人类标注的 SFT (Supervised Fine-Tuning) 数据来教会模型"如何思考"，而是直接将模型置于一个 **结果可验证 (Verifiable)** 的环境中，通过大规模的强化学习（通常是 GRPO）让模型 **"自学" (Self-Evolve)** 出推理能力。DeepSeek R1 的 "Aha Moment"（顿悟时刻）正是这一路线的产物。

## 1. 核心理念 (Core Philosophy)

### 1.1 SFT 的局限性 (The Limits of SFT)
传统的 SFT 依赖于人类写好的思维链 (Chain of Thought, CoT)。
然而，人类的思维过程往往是隐式的、跳跃的，或者人类自己也写不出最完美的推理步骤（特别是对于奥数题或复杂代码）。
**"Imitation Learning has a ceiling" (模仿学习有天花板)** —— 模型永远只能逼近人类的平均水平，无法超越。

### 1.2 回归纯粹的 RL (Return to Pure RL)
RLVR 提出：如果我们只告诉模型**最终答案对对**，不告诉它怎么做，让它自己去试，会发生什么？
DeepSeek 的实验表明，在给予足够的计算资源和正确设计的环境后，模型会自动涌现出：
1.  **Self-Verification (自我验证)**: 主动检查前面的步骤。
2.  **Backtracking (回溯)**: 发现路走不通时推倒重来。
3.  **Long CoT (长思维链)**: 思考过程变得极长，以确保准确性。

这种能力不是教出来的，是 **"逼"** 出来的。

---

## 2. 形式化定义 (Formal Definition)

### 2.1 任务环境 (Task Environment)

定义任务空间 $\mathcal{T}$，其中的每个任务 $x$ 都有一个唯一确定的验证函数 $V(y)$。
$$ V(y) = \begin{cases} 1, & \text{if } \text{extract\_answer}(y) == \text{ground\_truth} \\ 0, & \text{otherwise} \end{cases} $$
典型的 RLVR 任务包括：
*   **Math**: LeetCode 判题、AIME 答案验证。
*   **Code**: 单元测试通过率。
*   **Logic**: 形式化证明检查器 (Lean/Coq)。

### 2.2 奖励函数设计 (Reward Engineering)

虽然最终奖励是简单的 $0/1$，但在 DeepSeek-R1 中，引入了复合奖励信号：

$$ R_{total} = \alpha R_{acc} + \beta R_{format} $$

1.  **准确性奖励 (Accuracy Reward, $R_{acc}$)**: 二值奖励，对则赏，错则罚。
2.  **格式奖励 (Format Reward, $R_{format}$)**: 这一点至关重要。为了让模型学会结构化思考（例如把思考过程包在 `<think>` 标签里），必须强制约束其输出格式。
    *   例如：如果输出包含 `<think>...</think>\n<answer>...</answer>`，则 $R_{format} = 1$。
    *   这个约束迫使模型将 **"潜意识的思考"** 显式化，变成可读的 Token 流。

### 2.3 训练算法 (Training Algorithm)

RLVR 通常配合 **GRPO (第8章)** 使用。
这是因为 RLVR 的奖励环境是确定的，不需要 Value Network 来估计期望，Group Relative 只需比较同一组采样中的好坏即可。

$$ \mathcal{L}_{GRPO} = -\frac{1}{N} \sum_{i=1}^N \left[ \frac{r_i - \bar{r}}{\sigma} \frac{\pi(y_i|x)}{\pi_{old}(y_i|x)} - \beta D_{KL} \right] $$

---

## 3. 涌现现象 (Emergent Behaviors)

### 3.1 The "Aha Moment"

在训练初期，模型的 CoT 往往是混乱的、试探性的。Acc 近乎 0。
随着训练步数增加，突然在某个 Checkpoint，模型开始学会：
> *"Wait, let me double check that calculation..."*
> *"No, that approach leads to a contradiction. Let's try..."*

这种**自我纠错 (Self-Correction)** 的 Loop 一旦形成，Acc 就会指数级上升。这被称为 RLVR 的顿悟时刻。

### 3.2 语言混杂 (Language Mixing)

DeepSeek R1 报告了一个有趣的现象：在多语言训练中，模型会自发地在 `<think>` 阶段使用它最擅长的语言（通常是英语或高质量中文）进行思考，然后在 `<answer>` 阶段切换回目标语言。
这证明了 **思维 (Reasoning)** 与 **表达 (Expression)** 的解耦。

---

## 4. 实现架构 (Implementation Architecture)

一个典型的 RLVR 系统包含三个组件：

### Mermaid 流程图

```mermaid
graph TD
    A[Prompt Pool (Math/Code)] -->|Sample x| B[Actor (LLM)]
    B -->|Generate Group y_1...y_G| C[Verifiable Environment]
    
    subgraph Env ["Environment / Compiler / Judge"]
        C1["Format Checker"] -->|"Has <think>?"| R_f["R_format"]
        C2["Answer Extractor"] -->|"Regex \\boxed{}"| Ans
        Ans -->|"Compare Ground Truth"| R_a["R_accuracy"]
    end
    
    C -->|"Calculate R_total"| D["GRPO Computation"]
    D -->|"Advantage A_i"| E["Update Actor"]
    
    style Env fill:#e1f5fe,stroke:#01579b
    style B fill:#fff9c4,stroke:#fbc02d
```

---

## 5. 总结与展望 (Conclusion)

RLVR 证明了 **Data Scale (数据规模)** 不是限制 LLM 发展的唯一瓶颈，**Compute Scale (计算规模)** ——即在训练和推理时让模型"想"得更久——可以突破数据的天花板。

DeepSeek R1 的成功不仅是一个模型的成功，更是 RLVR 这一方法论的胜利。它预示着未来我们可能会看到更多不需要人类数据的 **"Cold Start" (冷启动)** 强化学习。
