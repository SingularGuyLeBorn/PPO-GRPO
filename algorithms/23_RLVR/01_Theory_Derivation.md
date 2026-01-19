# 第23章 RLVR (RL from Verifiable Rewards)

## 1. 背景 (Background)

2025 年初，**DeepSeek R1** 的横空出世证明了纯 RL (Pure RL) 在推理任务上的巨大潜力。
RLVR (Reinforcement Learning from Verifiable Rewards) 指的是在那些**结果可验证**的任务（如数学题、代码生成、逻辑谜题）中，直接使用确定性的程序反馈作为奖励信号来训练 LLM。

## 2. 核心思想 (Core Ideas)

### 2.1 结果奖励 vs 过程奖励 (Outcome vs Process)
*   **ORM (Outcome Reward Model)**: 只看最终答案对不对。容易导致 Reward Hacking。
*   **PRM (Process Reward Model)**: 对推理过程的每一步进行打分。RLVR 倾向于利用 PRM 或 MCTS (蒙特卡洛树搜索) 来引导搜索。

### 2.2 思维链的涌现 (Emergence of CoT)
当我们在通过率 (Pass@K) 上进行大规模 RL 训练时，模型会自发地学会“打草稿”、“自我验证”和“回溯”。这被称为 **Aha Moment**。

## 3. 实现逻辑

1.  **Environment**: 一个包含不可知答案的数学/代码环境。
2.  **Verifier**: 一个确定性的函数 `verify(answer) -> bool`。
3.  **Policy**: LLM 生成 CoT。
4.  **Feedback**: 如果验证通过，给予巨大的稀疏奖励 (+1)；否则 (-1)。
5.  **Algorithm**: 通常配合 GRPO 或 PPO 使用。

本章节将实现一个简单的 **算术推理环境 (Arithmetic Reasoning Env)** 来模拟这一过程。
