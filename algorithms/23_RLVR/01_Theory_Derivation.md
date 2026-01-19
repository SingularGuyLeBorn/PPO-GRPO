# 第23章 RLVR (Reinforcement Learning from Verifiable Rewards)

> **"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"**  
> *arXiv:2501.12948, January 2025*  
> **Authors**: DeepSeek AI Team

---

> [!IMPORTANT]
> **RLVR (DeepSeek-R1)** 的出现标志着 LLM 训练进入了 **"Post-SFT Era" (后 SFT 时代)**。
> 长期以来，业界公认的 Scaling Law 是 "More Data, Better Model"。但 DeepSeek R1 证明了：**当验证（Verification）比生成（Generation）容易时，RL 可以让模型通过自我博弈（Self-Play）超越人类数据的上限。**
> 这让人联想到 AlphaGo Zero：不再学习人类棋谱，而是直接学习围棋规则。对于数学和代码，编译器和判题器就是那个"围棋规则"。

## 1. 核心矛盾：模仿 vs 探索 (Imitation vs Exploration)

### 1.1 SFT 的天花板 (The Ceiling of SFT)
Supervised Fine-Tuning (SFT) 本质上是 **Behavior Cloning (行为克隆)**。
$$ \max_\theta \sum_{(x, y) \in D} \log \pi_\theta(y|x) $$
模型学到的是"人类标注者认为正确的步骤"。如果人类标注者自己都犯了错，或者步骤不是最优的，模型也会照单全收。
**结论**: SFT 模型只能逼近人类平均水平，很难超越最强人类。

### 1.2 RLVR 的突破 (The Breakthrough of RLVR)
RLVR 改变了目标：
$$ \max_\theta \mathbb{E}_{y \sim \pi_\theta} [R(y)] $$
这里 $R(y)$ 是由环境（此时充当上帝视角）给出的客观真理。
*   **Math**: 答案是否等于标准答案？
*   **Code**: 所有 Unit Test 是否通过？

在这种机制下，模型不再试图"取悦"人类标注者，而是试图"征服"客观问题。它可能会发现人类未曾教过的解题捷径（Shortcut）或更深层的逻辑链。

---

## 2. DeepSeek R1-Zero: 纯粹的强化学习 (Pure RL)

DeepSeek 团队首先尝试了 **R1-Zero**：完全不使用任何 SFT 数据，直接在 Base Model 上跑 RL。

### 2.1 算法流程 (Algorithm Workflow)

1.  **Prompt Pool**: 准备数万道数学/代码题 $(x_i, y^*_{i})$。
2.  **Rollout**: 模型 $\pi_\theta(x_i)$ 生成输出 $y_i$。
3.  **Reward**:
    *   $r_{acc} = 1$ if $\text{check}(y_i) == \text{Pass}$ else $0$
    *   $r_{fmt} = \epsilon$ if `<think>` tags are correct.
4.  **Update**: 使用 **GRPO** (Group Relative Policy Optimization) 进行更新。

### 2.2 顿悟时刻 (The "Aha" Moment)
在 R1-Zero 的训练日志中，研究人员观察到了令人震惊的现象：
*   **Step 0-500**: 模型胡言乱语，准确率极低。
*   **Step 1000**: 模型开始尝试延长 `<think>` 的内容。
*   **Step 2000**: **顿悟 (Phase Transition)** 发生。模型学会了**自读 (Self-Read)** 和 **回溯 (Backtracking)**。
    *   *Example*: "Wait, previous step implies x=2, but condition says x>5... Let me check again."
*   **Step 5000**: 准确率从 15% 飙升至 70%，超越了经过 SFT 的同类模型。

这一过程证明了：**推理能力 (Reasoning)** 是一种可以通过激励机制**内生涌现 (Emergent)** 的能力，而非必须通过外在灌输。

---

## 3. 形式化定义与奖励设计 (Formalism & Reward Design)

### 3.1 奖励函数的细节 (Reward Function Details)

为了防止 Reward Hacking（例如模型只输出答案不输出过程，或者通过乱码骗过编译器），DeepSeek 设计了复合奖励：

$$ R_{total} = \alpha \cdot R_{accuracy} + \beta \cdot R_{format} $$

*   **$R_{accuracy}$**: 结果正确性。这是硬指标。
*   **$R_{format}$**: 强制结构化思考。
    *   要求输出必须符合正则：`<think>(.*)</think>\n<answer>(.*)</answer>`。
    *   这迫使模型将 **System 2 (慢思考)** 和 **System 1 (快回答)** 分离。`<think>` 部分对应 System 2，`<answer>` 部分对应 System 1。

### 3.2 为什么使用 GRPO 而不是 PPO？

在 RLVR 场景下，**Value Network (Critic)** 极其难训。
*   对于一道数学题，过程可能千变万化。在每一步准确估计 $V(s)$ 需要 Critics 具备比 Policy 强得多的数学能力。
*   GRPO 放弃了 $V(s)$，直接比较同一组采样 $(y_1, \dots, y_G)$：
    $$ A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r}) + \epsilon} $$
*   这种 "Group-wise Comparison" 极大地降低了训练门槛和显存消耗（Saving 50% VRAM）。

---

## 4. 衍生问题与 DeepSeek R1 (Problems & Solutions)

R1-Zero 虽然强大，但存在问题：
1.  **可读性差**: `<think>` 过程可能是中英夹杂的，甚至包含人类看不懂的自我独白。
2.  **不稳定性**: 训练容易陷入局部最优（如死循环）。

**DeepSeek R1 (正式版)** 引入了 **"Cold Start" Data (冷启动数据)**：
*   先用少量高质量的长思维链数据 (Long CoT SFT) 微调 Base Model。
*   让模型学会："哦，原来思考是要用这种清晰的格式写出来的"。
*   然后再进行大规模 RLVR。

这被称为 **SFT-guided RL**：既保留了 RL 的探索能力，又规范了输出的可读性。

---

## 5. 架构图解 (Architecture Diagram)

> **Fixed Mermaid Syntax**: 移除了特殊字符，确保兼容性。

```mermaid
graph TD
    A[Prompt Pool Math Code] -->|Sample x| B[Actor LLM]
    B -->|Generate Group y1...yG| C[Verifiable Environment]
    
    subgraph Env ["Environment / Judge"]
        C1["Format Checker"] -->|"Has Think Tag?"| R_f["R_format"]
        C2["Answer Extractor"] -->|"Regex Boxed Answer"| Ans
        Ans -->|"Compare Ground Truth"| R_a["R_accuracy"]
    end
    
    C -->|"Calculate R_total"| D["GRPO Computation"]
    D -->|"Advantage A_i"| E["Update Actor"]
    
    style Env fill:#e1f5fe,stroke:#01579b
    style B fill:#fff9c4,stroke:#fbc02d
```

---

## 6. 总结与未来 (Conclusion & Future)

RLVR 并没有发明新的算法（GRPO/PPO 都是旧的），它的贡献在于**验证了路径的可行性**。
它告诉我们：
1.  **推理不需要大规模标注**：有了 Verifier，推理数据可以无限生成。
2.  **计算换智能 (Compute for Intelligence)**：Inference 时的 token 越多（思考越久），智能越高。

这可能是通向 AGI 的最快路径之一：构建一个**World Model (世界模型)** 作为通用的 Verifier，然后让 Agent 在其中无限 Self-Play。
