# 第24章 OREO (Offline Reasoning Optimization)

> **"OREO: An Offline Reinforcement Learning Method for Enhancing LLM Multi-Step Reasoning"**  
> *arXiv:2412.16145, December 2024*  
> **Authors**: Huaijie Wang, et al.

---

> [!IMPORTANT]
> **OREO** 解决了 DPO 在多步推理中的核心痛点：**粗粒度的信用分配 (Coarse-grained Credit Assignment)**。
> 在推理任务中，成功往往是脆弱的（一步错，步步错），而失败是普遍的。DPO 将整个失败的轨迹标记为负样本，这极大地浪费了其中可能包含的 90% 的正确步骤。OREO 通过引入 **Token-level Value Function**，在离线数据中实现了细粒度的"去伪存真"。

## 1. 痛点分析 (Problem Analysis)

### 1.1 DPO 的局限 (The Limit of DPO)

DPO 的损失函数依赖于偏好对 $(y_w, y_l)$：
$$ \mathcal{L}_{DPO} = - \log \sigma \left( \beta \log \frac{\pi(y_w)}{\pi_{ref}(y_w)} - \beta \log \frac{\pi(y_l)}{\pi_{ref}(y_l)} \right) $$

这里隐含了一个假设：$y_w$ 优于 $y_l$。
但在复杂的数学推理中：
*   $y_l$ (Long WRONG answer): 可能前 99 步都是完美的，只有最后一步算错了。
*   $y_w$ (Short RIGHT answer): 可能只是蒙对了答案，过程完全不可读。

直接压制 $y_l$ 会导致模型以此为戒，遗忘掉那 99 步正确的推理逻辑。这就是 **Sparse Reward (稀疏奖励)** 下的 **Credit Assignment (信用分配)** 难题。

---

## 2. 理论框架 (Theoretical Framework)

OREO 提出回归到 RL 的本质：**Soft Bellman Equation**。

### 2.1 软贝尔曼方程 (Soft Bellman Equation)

在最大熵 RL (Max-Entropy RL) 框架下，最优的 Q 函数 $Q^*(s, a)$ 满足：

$$ Q^*(s, a) = r(s, a) + \gamma \mathbb{E}_{s' \sim P(\cdot|s,a)} \left[ \log \sum_{a'} \exp(Q^*(s', a')) \right] $$

OREO 的核心思想是：利用离线数据 (Offline Data) 训练一个 Value Network $V_\phi(s)$ 来逼近这个 $Q^*$。
由于我们处理的是 Token 生成，且环境是确定的（对于 LLM，下一个 Token 确定的情况下，状态转移是确定的），公式可以简化。

### 2.2 价值函数学习 (Value Function Learning)

OREO 使用 MSE 来训练价值函数 $V_\phi(s_t)$，使其预测当前 Token 之后能获得的最终回报（Return）。
为了处理 OOD (Out-Of-Distribution) 动作，OREO 借鉴了 CQL (Conservative Q-Learning) 的思想，但进行了一定简化。主要目标是让 $V(s)$ 能够准确区分同一 Prompt 下不同推理路径的质量。

### 2.3 策略提取 (Policy Extraction)

一旦有了 $V(s)$，我们可以推导出最优 Soft Policy：
$$ \pi^*(a|s) \propto \exp \left( \frac{Q^*(s, a)}{\alpha} \right) $$

OREO 不直接求解该分布，而是通过 **AWR (Advantage Weighted Regression)** 的方式来更新 Policy：

$$ \mathcal{L}_{policy} = - \mathbb{E}_{(s, a) \sim \mathcal{D}} \left[ w(s, a) \log \pi_\theta(a|s) \right] $$

权重 $w(s, a)$ 定义为：
$$ w(s, a) = \exp \left( \frac{\hat{Q}(s, a) - V(s)}{\alpha} \right) $$

在代码实现中，这通常简化为直接用 Value 加权：
$$ w_t = \exp(V(s_t) / \alpha) $$

这意味着：**Policy 只应该模仿那些 Value 高的 Token 生成步骤。**

---

## 3. OREO 的算法优势

### 3.1 拯救 "Negative" 样本
回到 1.1 的例子。对于那个"前 99 步对，最后 1 步错"的负样本：
*   OREO 的 Value Model 会给前 99 个 Token 预测很高的 Value（因为它们看起来导向正确）。
*   只给最后那个错误的 Token 预测极低的 Value。
*   在 Weighted Regression 中，Policy 会**大力学习**这 99 个正确的 Token，而忽略最后那个。

这完美解决了 DPO "泼洗澡水连孩子带走" 的问题。

### 3.2 离线到在线的桥梁
OREO 是 Offline 的，但训练出的 Value Model 非宝贵。它可以用于：
1.  **Test-Time Search**: 在推理时辅助 Beam Search 或 MCTS。
2.  **Online RL**: 作为 PPO 训练的初始化 Critic。

---

## 4. 架构图解

```mermaid
graph LR
    subgraph Data [Offline Dataset]
        Trajectory["Prompt + CoT + Reward"]
    end
    
    Data --> V_Learn["Train Value Model"]
    V_Learn -->|"MSE Loss"| V_Net["Value Network V(s)"]
    
    Data --> Calc_W["Calculate Weights"]
    V_Net --> Calc_W
    
    Calc_W -->|"w = exp(V/alpha)"| W_Reg["Weighted Regression"]
    W_Reg -->|"Cross Entropy"| Policy["Policy Model"]
    
    style V_Learn fill:#e8f5e9,stroke:#2e7d32
    style W_Reg fill:#fff3e0,stroke:#ef6c00
```

## 5. 总结

OREO 证明了在 LLM 推理时代，**Value Function (价值函数)** 并没有过时。
相反，在数据稀缺、长程推理的场景下，显式的 Value Modeling 是比隐式 Preference Modeling (DPO) 更高效的手段。
它是 "System 2" 慢思考模型训练的重要基石。
