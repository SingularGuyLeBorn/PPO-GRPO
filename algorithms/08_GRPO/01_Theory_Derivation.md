# 第8章：组相对策略优化 (Group Relative Policy Optimization, GRPO)

**论文信息**：
- **标题**：DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
- **作者**：Zhihong Shao et al. (DeepSeek)
- **年份**：2024
- **arXiv**：2402.03300
- **PDF**：见 `papers/` 目录

**前置知识**：PPO（第5章）、DPO（第7章）

---

## 0. 本章目标

GRPO是**DeepSeek的核心创新**，也是DeepSeek-R1成功的关键因素之一。

> **GRPO的核心思想**：用组内均值作为基线，消除对价值网络的需求。

本章将：

1. 解释为什么GRPO比PPO更适合LLM
2. 详细推导GRPO的优势估计公式
3. 讨论标准差归一化的争议（Dr. GRPO）
4. 介绍GRPO的变体（GSPO、GMPO、DAPO）
5. 展示完整的代码实现

---

## 1. 从PPO到GRPO的动机

### 1.1 PPO在LLM中的问题

回顾PPO的优势估计需要**价值网络** $V_\phi(s)$：

$$A_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

**LLM场景的问题**：

1. **价值网络开销**：需要额外训练一个与LLM同等规模的价值网络
2. **训练不稳定**：价值网络和策略网络需要同步训练
3. **显存占用**：多一个模型副本，显存需求翻倍

### 1.2 GRPO的解决方案

**核心洞察**：在LLM生成场景，我们可以对同一个prompt采样多个response，用**组内均值**作为基线！

$$A_i = R_i - \underbrace{\bar{R}}_{\text{组均值}}$$

**优势**：
- 无需价值网络 → 节省显存
- 无需训练价值函数 → 更稳定
- 更符合LLM的评估方式（比较多个response）

---

## 2. GRPO的数学推导

### 2.1 组采样设置

对于每个prompt $x$，采样 $G$ 个response：

$$\{y_1, y_2, \ldots, y_G\} \sim \pi_\theta(\cdot | x)$$

每个response获得奖励：

$$R_i = r(x, y_i) \quad \text{for } i = 1, \ldots, G$$

### 2.2 优势估计

**原始GRPO**使用归一化的优势：

$$\boxed{A_i = \frac{R_i - \bar{R}}{\sigma_R + \epsilon}}$$

其中：
- $\bar{R} = \frac{1}{G} \sum_{j=1}^G R_j$：组内均值（作为基线）
- $\sigma_R = \sqrt{\frac{1}{G-1} \sum_{j=1}^G (R_j - \bar{R})^2}$：组内标准差
- $\epsilon$：数值稳定项（如 $10^{-5}$）

![GRPO组采样与优势估计](images/group_sampling.png)

*图注：GRPO对每个prompt采样G个response，使用组内均值作为基线。正奖励差 → 正优势，负奖励差 → 负优势。*

### 2.3 GRPO损失函数

基于PPO的裁剪目标，但使用组优势：

$$\mathcal{L}^{GRPO} = -\mathbb{E}_{x}\left[\frac{1}{G}\sum_{i=1}^G \min\left(r_i(\theta) A_i, \text{clip}(r_i, 1-\epsilon, 1+\epsilon) A_i\right)\right]$$

其中概率比：
$$r_i(\theta) = \frac{\pi_\theta(y_i | x)}{\pi_{\theta_{old}}(y_i | x)}$$

**关键区别**：

| 方面 | PPO | GRPO |
|------|-----|------|
| 基线 | 价值网络 $V(s)$ | 组均值 $\bar{R}$ |
| 优势 | TD误差/GAE | $(R_i - \bar{R})/\sigma$ |
| 采样 | 单个轨迹 | 组采样（G个response） |

### 2.4 完整目标函数

加上KL惩罚防止偏离参考模型：

$$\mathcal{L} = \mathcal{L}^{GRPO} + \beta \cdot \mathbb{E}\left[D_{KL}(\pi_\theta \| \pi_{ref})\right]$$

---

## 3. 标准差归一化争议 (Dr. GRPO)

### 3.1 问题发现

论文 "Dr. GRPO" 指出原始GRPO中除以标准差可能有问题：

**问题1：方差坍缩**
当所有response奖励相近时，$\sigma_R \to 0$，导致优势爆炸。

**问题2：信号放大**
即使原始奖励差很小，归一化后可能变得很大。

### 3.2 Dr. GRPO的建议

**移除标准差归一化**：

$$A_i^{Dr} = R_i - \bar{R}$$

这样优势直接反映奖励差距，更稳定。

### 3.3 代码对比

```python
# 原始GRPO
def grpo_advantage(rewards, group_size, eps=1e-5):
    rewards = rewards.view(-1, group_size)
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return ((rewards - mean) / (std + eps)).view(-1)

# Dr. GRPO (推荐)
def dr_grpo_advantage(rewards, group_size):
    rewards = rewards.view(-1, group_size)
    mean = rewards.mean(dim=1, keepdim=True)
    return (rewards - mean).view(-1)
```

---

## 4. GRPO变体

### 4.1 GSPO (Group Sequence Policy Optimization)

**来源**：Qwen3技术报告

**创新**：序列级重要性比率

$$r^{GSPO}(\theta) = \exp\left(\sum_t \log \pi_\theta(y_t|y_{<t}) - \sum_t \log \pi_{old}(y_t|y_{<t})\right)$$

而不是token级别的比率乘积。

### 4.2 GMPO (Geometric Mean Policy Optimization)

**创新**：使用几何均值而不是算术均值

$$r^{GMPO} = \left(\prod_t \frac{\pi_\theta(y_t)}{\pi_{old}(y_t)}\right)^{1/T}$$

**优势**：对异常值更鲁棒。

### 4.3 DAPO (Decoupled Clip + Dynamic Sampling)

**来源**：ByteDance

**核心创新**：

1. **解耦裁剪**：对正负优势使用不同裁剪边界
   ```python
   if advantage > 0:
       clipped = clamp(ratio, max=1+eps)  # 只裁上界
   else:
       clipped = clamp(ratio, min=1-eps)  # 只裁下界
   ```

2. **动态采样**：过滤掉全零奖励的prompts

3. **Token级损失**：而不是序列级

### 4.4 变体对比

| 算法 | 优势归一化 | 裁剪方式 | 采样策略 |
|------|------------|----------|----------|
| GRPO | / std | 双边裁剪 | 固定 |
| Dr-GRPO | 无 | 双边裁剪 | 固定 |
| GSPO | / std | 序列级裁剪 | 固定 |
| DAPO | 无 | 解耦裁剪 | 动态过滤 |

---

## 5. 实现细节

### 5.1 组采样

```python
def group_sample(model, prompts, group_size=8, max_length=512):
    """对每个prompt生成group_size个response"""
    all_responses = []
    for prompt in prompts:
        responses = model.generate(
            prompt,
            num_return_sequences=group_size,
            max_length=max_length,
            do_sample=True
        )
        all_responses.extend(responses)
    return all_responses
```

### 5.2 奖励计算

奖励可以来自：
- **奖励模型**：用于一般对话
- **规则验证器**：用于数学/代码（DeepSeek-R1的选择）

```python
def compute_rewards(responses, reward_type="rm"):
    if reward_type == "rm":
        return reward_model(responses)
    elif reward_type == "math_verifier":
        return [1.0 if verify_math_answer(r) else 0.0 for r in responses]
```

### 5.3 序列log概率

```python
def compute_sequence_log_probs(model, input_ids, attention_mask):
    """计算序列的总log概率"""
    outputs = model(input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    
    log_probs = F.log_softmax(logits, dim=-1)
    per_token_logp = torch.gather(
        log_probs, dim=2, index=labels.unsqueeze(-1)
    ).squeeze(-1)
    
    return (per_token_logp * attention_mask[:, 1:]).sum(dim=-1)
```

---

## 6. 本章总结

### 6.1 核心公式

| 公式名称 | 数学表达式 |
|----------|------------|
| 组优势 (原始) | $A_i = (R_i - \bar{R}) / \sigma_R$ |
| 组优势 (Dr.) | $A_i = R_i - \bar{R}$ |
| GRPO损失 | $-\mathbb{E}[\min(r_i A_i, \text{clip}(r_i) A_i)]$ |
| 组均值基线 | $\bar{R} = \frac{1}{G}\sum_j R_j$ |

### 6.2 GRPO的贡献

1. **消除价值网络**：大幅减少显存和训练复杂度
2. **更适合LLM**：与LLM的生成式评估方式匹配
3. **DeepSeek成功基石**：R1系列的核心训练算法
4. **催生一系列变体**：GSPO、GMPO、DAPO等

---

## 7. 开源实现参考

- **verl**: https://github.com/volcengine/verl (官方支持GRPO)
- **OpenRLHF**: https://github.com/OpenLLMAI/OpenRLHF
- **TRL**: 即将支持

---

**下一章预告**：[第9章：DAPO与解耦裁剪](../09_DAPO/01_Theory_Derivation.md)
