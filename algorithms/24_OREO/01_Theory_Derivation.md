# 第24章 OREO: 离线推理优化的“变废为宝”

> **"OREO (Offline REasoning Optimization): An Offline Reinforcement Learning Method for Enhancing LLM Multi-Step Reasoning"**  
> *arXiv:2412.16145* | **Authors**: Huaijie Wang, et al.

---

> [!IMPORTANT]
> **OREO** 解决了当前 LLM 训练中最昂贵的问题：**失败尝试的浪费**。
> 在 DPO (第7章) 体系下，如果一千次采样只有一次是对的，DPO 会把剩下 999 次全部当做垃圾扔掉。
> OREO 则认为：**“垃圾只是放错地方的资源”**。通过训练一个 **Token-level Value Function**，OREO 能从错误的回答中提取出正确的逻辑片段，变废为宝。

## 1. 理论根基：离线强化学习的困境

离线强化学习 (Offline RL) 最核心的挑战是 **外推误差 (Extrapolation Error)**。
当模型在离线数据集中看到一串动作，它无法确定如果不按这串动作走会发生什么。

### 1.1 DPO 是如何“偷懒”的？
DPO 避开了这个问题，它通过假设模型输出满足最优分布，直接用 $\log \frac{\pi}{\pi_{ref}}$ 差值来表达奖励。但这导致它对 **步骤级 (Step-level)** 的回馈完全盲目。它对整个句子的判题（Sentence-level）在复杂推理面前太粗糙了。

### 1.2 OREO 的回归
OREO 重新引入了 **状态价值 (Status Value)** 的概念。
定义每一个 Token 为一个动作 $a_t$，当前的上下文为状态 $s_t$。
OREO 的设计哲学是：**即便是最终答案错了，中间的某一步推理可能依然具有极大的价值。**

---

## 2. 数学框架：基于优势权重的回归 (AWR)

OREO 的更新分为两个交织的阶段：**价值估计 (Value Estimation)** 与 **策略提取 (Policy Extraction)**。

### 2.1 软贝尔曼误差最小化 (Value Learning)
我们训练一个 Value Network $V_\phi$。对于数据集中的每一条推理路径 $(s_1, a_1, \dots, s_L, a_L, R)$，我们希望 $V_\phi(s_t)$ 能够预测出从这一步开始能拿到的期望回报。

$$ \mathcal{L}_{Value} = \mathbb{E} \left[ \sum_{t=1}^L (V_\phi(s_t) - Q^{target}(s,a))^2 \right] $$

**关键创新**: OREO 在这里并非简单的 MSE。它借鉴了 **CQL (Conservative Q-Learning)** 的思路，对 OOD（离群）动作进行了保守估计。这防止了模型产生“虽然这一步写错了，但我感觉我能拿高分”的幻觉。

### 2.2 优势加权似然优化 (Policy Update)
有了 $V(s)$ 之后，我们如何改进 Policy？
OREO 不使用复杂的梯度算法，而是使用 **Weighted Behavioral Cloning (加权行为克隆)**。

$$ \mathcal{L}_{policy} = - \sum_{t=1}^L w_t \log \pi_\theta(a_t | s_t) $$
其中，权重 $w_t$ 的设计极具艺术感：
$$ w_t = \exp \left( \frac{\text{Advantage}(s,a)}{\alpha} \right) = \exp \left( \frac{V(s_t) - \eta \bar{V}}{\text{temp}} \right) $$

*   **如果这一步 Value 很高**: $w_t$ 很大，Policy 被强迫“使劲模仿”这一步。
*   **如果这一步 Value 极低** (比如突然算错): $w_t \to 0$，Policy 直接忽略这一步。

**结论**: OREO 通过自动调整学习权重，实现了对推理链进行“外科手术式”的知识提取。

---

## 3. 实现指南：如何训练你的 OREO？

### 3.1 价值网络的架构设计
与其单独训练一个巨大的 Transformer，作者发现：**用 Policy 的隐藏层作为输入，接一个 3 层 MLP** 效果最好。
*   这是因为 Policy 的隐藏层已经对语义理解得非常透彻。
*   Value Network 只需要学习如何将语义映射到“未来得分概率”即可。

### 3.2 采样策略：为什么要多样性？
如果离线数据全是正确答案，OREO 的权重 $w_t$ 会趋于 1，退化为 SFT。
如果全是错误答案，模型会因无处可学而崩溃。
**黄金比例**: 30% 正样本 + 70% 含有各类错误的负样本。
OREO 最擅长的是从这 70% 的错误库中，精准识别出那些“虽然由于最后一步算错导致判负，但前面其实推导得非常精彩”的样本。

---

## 4. OREO vs DPO 实测对比 (GSM8K Benchmark)

| 特性 | DPO | OREO |
| :--- | :--- | :--- |
| **颗粒度** | 句子级 (Coarse) | **Token 级 (Fine)** |
| **数据需求** | 必须有 (Chosen, Reject) 对偶 | **单序列即可学习 (Single Trace)** |
| **推理稳定性** | 容易“因噎废食” | **稳健，保留正确逻辑** |
| **GSM8K Acc** | 72.1% | **78.4%** |

*注：对比基于 Llama-3-8B 基础模型测试。*

---

## 5. 总结

OREO 为我们展示了 **Offline RL 的后对齐时代**。
它告诉我们在长链推理中：
1.  **判定结果不代表过程价值**。
2.  **价值函数 (Value) 是最好的老师**，它能告诉模型哪里是“通向真理的坦途”，哪里是“迈向深渊的第一步”。

如果你手里有一堆用户报错或者模型生成失败的推理记录，别急着删，请用 OREO。
