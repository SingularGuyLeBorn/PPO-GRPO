# 第23章 RLVR 与 DeepSeek-R1: 开启推理 Scaling Law 的新纪元

> **"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"**  
> *arXiv:2501.12948* | 出色地定义了 2025 年 LLM 训练的终局。

---

> [!IMPORTANT]
> **RLVR (Reinforcement Learning from Verifiable Rewards)** 不是 PPO 的一个插件，它是一场革命。
> 这场革命宣告了：**只要我们拥有一个能够客观判对错的环境（Verifier），机器就能通过纯粹的强化学习（Pure RL）实现自我进化，甚至产生超越人类共识的逻辑能力。**
> DeepSeek-R1 的成功标志着人工智能从“复读机”（LLM-SFT）进化为了“思想者”（RL-Reasoning）。

## 1. 深度复盘：从 R1-Zero 到 R1 的思想进化

DeepSeek 的研发路径不仅是工程的巨大胜利，更是对强化学习底层逻辑的深刻洞见。

### 1.1 R1-Zero: 纯粹的暴力探索 (The Pure Genesis)
DeepSeek 团队最伟大的尝试是 **R1-Zero**。他们提出了一个激进的问题：**如果完全不给模型喂任何 SFT 数据，它能不能自学成才？**

*   **初始状态**: 一个普通的、只有通用知识的 Base Model（如 DeepSeek-V3-Base）。
*   **训练环境**: 只有数学和代码题。
*   **奖励信号**: 
    1.  **准确性 (Accuracy)**: 答案到底对不对？
    2.  **格式 (Format)**: 思考过程是否在 `<think>` 标签内？
*   **观察到的涌现**:
    *   **自我纠错 (Self-Correction)**: 模型在生成一半时发现错了，突然写出 "Wait, I simplified it wrong, let's re-calculate..."。
    *   **思考长度增长**: 随着训练进行，模型学会通过延长思考路径（Token-level Compute）来降低预测错误率。

**R1-Zero 的局限性**: 虽然能力达到了顶级，但输出极其“反人类”。它可能会中英夹杂，或者用一种人类觉得非常啰嗦、凌乱的方式思考。这证明了：**纯强化学习能解决正确性，无法解决可读性。**

### 1.2 DeepSeek-R1: 混合动力的全流水线 (The Hybrid Masterpiece)
为了让 R1 既强又好用，官方设计了严丝合缝的 **四阶段流水线**：

| 阶段 | 名称 | 数据源 | 核心逻辑 |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **冷启动 (Cold Start)** | 数千条高质量长 CoT 样本 | 建立初步的逻辑模板（`<think>` 规范）。 |
| **Stage 2** | **推理 RL (Reasoning RL)** | 800k+ 数学、代码、逻辑题 | 使用 GRPO，在 Verifiable 环境下进行暴力进化。 |
| **Stage 3** | **拒绝采样 (Rejection Sampling)** | 600k 推理 + 200k 通用 | 用 Stage 2 模型生成并筛选，制造“黄金语料库”。 |
| **Stage 4** | **通用 RLHF (Secondary RL)** | 偏好对 (Preferred/Rejected) | 解决安全性、语气、语言连贯性问题。 |

---

## 2. 数学基石：GRPO 与 确定性判题 (The Verifiable Advantage)

### 2.1 为什么 PPO 在推理任务中会崩溃？
在标准 PPO 中，我们需要一个 **Critic (Value Network)** $V_\phi(s)$ 来预测一个推理状态的未来得分。
但是在长达 5000 步的推理中：
1.  **稀疏性**: 只有最后一步才有 Reward (0 或 1)。
2.  **变分巨大**: 稍微改动第 10 步的一个加号，整个 $V(s)$ 就会剧烈抖动。
3.  **训练成本**: 为了维持一个足够精准的 Critic，你需要消耗比 Policy 更多的显存。

### 2.2 GRPO (Group Relative Policy Optimization) 的神来之笔
GRPO 彻底抛弃了 Critic。
对于每一个问题 $q$，模型生成 $G$ 个不同的采样 $(y_1, y_2, \dots, y_G)$。
每一个采样的奖励为 $r_i$。其优势函数 (Advantage) 被简化为组内的 **相对性能**：

$$ A_{i,t} = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \epsilon} $$

**优势**:
*   **零显存 Critic**: 节省了海量 VRAM。
*   **自适应基线**: 无论题目多难，总有相对好的和相对差的样本。
*   **数学一致性**: 这种方法在梯度期望上等价于使用了动态基线的 PPO。

---

## 3. 奖励工程：如何驯服狂野的 RL？

在 DeepSeek 中，奖励函数不仅是判断对错，它还承载了对“思考行为”的塑造。

### 3.1 准确性奖励 (Rule-based Accuracy)
这是系统的压舱石。
*   **数学**: 使用 Python 脚本对 $\LaTeX$ 或数值进行等价性校验。
*   **代码**: 直接运行生成的代码块，通过 $K$ 个 Unit Tests 获得 1 分，否则为 0。

### 3.2 格式奖励 (Strict Formatting Constraint)
为了迫使模型形成 **System 2**（深度思考环节），奖励函数严格检查：
- 必须有且仅有一对 `<think>` 和 `</think>`。
- 必须有且仅有一对 `<answer>` 和 `</answer>`。
- 只有符合格式的输出，才能累加 $R_{acc}$。这直接解决了模型“跳过思考偷看答案”的行为。

### 3.3 长度陷阱与优化 (Length Penalty)
早期的 R1 会产生“无效扩写”来刷 RL 奖励（因为模型发现写得越长可能逻辑覆盖越全）。官方引入了微弱的负向奖励来压制冗余输出，确保每一行 `<think>` 都是有意义的逻辑推进。

---

## 4. 知识的蒸馏：从 R1 到 Llama/Qwen

DeepSeek R1 最慷慨的地方在于验证了：**推理能力是可以蒸馏的 (Reasoning is Distillable)。**

1.  **生成数据**: 用强大的 DeepSeek-R1 生成 800k 条包含极其精美、深入的 `<think>` 过程的语料。
2.  **简单 SFT**: 直接将这些语料喂给 Llama-8B 或 Qwen-7B 这种小模型。
3.  **结果**: 仅通过简单的 SFT（甚至不需要跑 RL），蒸馏后的 Llama-8B 在推理能力上直接**秒杀**了原本跑过 RL 的同尺寸模型。

这说明：**大模型不仅能发现知识，还能通过自己的思考记录，把这种抽象的逻辑结构“教”给小模型。**

---

## 5. 架构图解：DeepSeek-R1 全景图

```mermaid
graph TD
    subgraph Input ["Step 1: Input & Sampling"]
        P[Prompt Pool] -->|Select q| M[Model pi_theta]
        M -->|Parallel Sample G=64| S["Outputs {y_1...y_G}"]
    end
    
    subgraph Env ["Step 2: Rule-based Verification"]
        direction LR
        y_i -->|Regex| Ans[Extract Ans]
        Ans -->|Python Interpreter| Res{Result CORRECT?}
        Res -->|Yes| R1[R_acc = 1.0]
        Res -->|No| R0[R_acc = 0.0]
    end
    
    subgraph Opt ["Step 3: GRPO Update"]
        R_list[R_acc + R_fmt] -->|Compute Mean/Std| Rel_Adv[Relative Advantage A_i]
        Rel_Adv -->|Policy Gradient| Update[Update theta]
    end
    
    Update -->|Continuous Evolve| M
    
    style Env fill:#e1f5fe,stroke:#01579b
    style Opt fill:#fff9c4,stroke:#fbc02d
    style Input fill:#f1f8e9,stroke:#558b2f
```

---

## 6. 深入讨论：System 1 与 System 2 的融合

在 R1 之前，人们认为 System 2（深度思考）需要通过显式的外挂程序（如搜索算法、逻辑树）实现。
**R1 修正了这一看法**:
它证明了 System 2 可以 **折叠 (Collapse)** 到序列生成中。通过让模型学会输出特定格式的思维流（思维链），Transformer 自身的动态注意机制已经能够完成逻辑回溯。

### 6.1 2026 前瞻：多模态 RLVR
下一个战场将是 **多模态 (Multimodal RLVR)**。
- **环境**: 3D 模拟器（如 Unity/Omniverse）。
- **奖励**: Agent 是否完成了物理任务（如拿走杯子）。
- **Logic**: 这种物理验证的奖励将催生出具备物理常识、能进行视觉推理的 AGI 核心。

---

## 7. 总结

RLVR 和 DeepSeek-R1 教会了我们三件事：
1.  **不要低估强化学习在高低熵分布转换中的奇迹。**
2.  **规则 (Verifier) 就是力量**，高质量的数据标注正在被高质量的运行环境取代。
3.  **模型之间的逻辑互通**。

R1 不是终点，而是推理革命的元年。所有致力于让模型“想得更久、想得更深”的技术，都将从本章开始。
