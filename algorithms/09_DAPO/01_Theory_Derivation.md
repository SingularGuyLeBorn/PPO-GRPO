# 第9章：DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization)

**论文信息**：
- **标题**：DAPO: An Open-Source LLM Reinforcement Learning System at Scale
- **作者**：ByteDance Seed Team
- **年份**：2025
- **arXiv**：2505.14953
- **验证**：Qwen2.5-32B在AIME 2024达到50分
- **PDF**：见 `papers/` 目录

**前置知识**：PPO（第5章）、GRPO（第8章）

---

## 0. 本章目标

DAPO是**ByteDance开源的大规模LLM RL训练系统**，提出了4个关键技术改进：

1. **Clip-Higher**：解耦裁剪，对正负优势使用不同边界
2. **Dynamic Sampling**：动态过滤无效样本
3. **Token-Level Loss**：Token级策略梯度损失
4. **Overlong Reward Shaping**：过长回复的奖励塑造

本章将详细解释每个技术的数学原理和实现细节。

---

## 1. 动机：GRPO的局限性

### 1.1 问题1：熵坍缩 (Entropy Collapse)

在长链式思维(CoT)推理中，GRPO会导致策略熵快速下降：

- **现象**：模型输出逐渐趋于确定性，探索能力丧失
- **原因**：标准PPO裁剪对正负优势使用对称边界

### 1.2 问题2：无效样本

当一个prompt的所有response都得到0奖励时：

- GRPO优势 $A_i = R_i - \bar{R} = 0 - 0 = 0$
- **结果**：这些样本不产生任何学习信号

### 1.3 问题3：Token-Sequence不匹配

GRPO使用序列级奖励但Token级优化：

- 奖励：整个response一个分数
- 梯度：每个token分别计算

---

## 2. DAPO的四大技术

### 2.1 Clip-Higher (解耦裁剪)

**核心思想**：对正负优势使用**不同的裁剪边界**。

**原始PPO裁剪**：
$$\text{clip}(r_t, 1-\epsilon, 1+\epsilon)$$

**DAPO解耦裁剪**：
$$\text{clip}^{DAPO}(r_t, A_t) = \begin{cases}
\min(r_t, 1+\epsilon_{high}) & \text{if } A_t > 0 \\
\max(r_t, 1-\epsilon_{low}) & \text{if } A_t < 0
\end{cases}$$

**参数设置**：
- $\epsilon_{high} = 0.28$（比标准0.2更宽）
- $\epsilon_{low} = 0.2$

![DAPO解耦裁剪](images/decoupled_clipping.png)

*图注：左边是PPO的对称裁剪[1-ε, 1+ε]，右边是DAPO的解耦裁剪。正优势时只裁上界，负优势时只裁下界。Clip-Higher允许更多探索。*

**为什么有效？**

1. **正优势时**：放宽上界允许更大的概率增益 → 鼓励探索
2. **负优势时**：保持下界约束 → 防止过度惩罚

**代码实现**：
```python
def dapo_clip(ratio, advantages, eps_high=0.28, eps_low=0.2):
    clipped = torch.where(
        advantages > 0,
        torch.clamp(ratio, max=1 + eps_high),  # 正优势: 只裁上界
        torch.clamp(ratio, min=1 - eps_low)    # 负优势: 只裁下界
    )
    return clipped
```

### 2.2 Dynamic Sampling (动态采样)

**核心思想**：过滤掉**全零奖励**的prompts。

**问题场景**：
```
Prompt X:
  Response 1: Reward = 0
  Response 2: Reward = 0
  Response 3: Reward = 0
  → 所有优势 = 0，无学习信号
```

**解决方案**：
1. 检测全零奖励的prompts
2. **动态补充**新prompts直到获得有效样本
3. 保持每批次有效样本数量

**伪代码**：
```python
def dynamic_sampling(prompts, model, reward_fn, group_size, min_valid=0.5):
    valid_samples = []
    while len(valid_samples) < len(prompts) * min_valid:
        responses = sample_responses(model, prompts, group_size)
        rewards = reward_fn(responses)
        
        # 过滤全零prompts
        for i, prompt_rewards in enumerate(rewards.view(-1, group_size)):
            if prompt_rewards.any():  # 有非零奖励
                valid_samples.append((prompts[i], responses[i], rewards[i]))
        
        # 补充新prompts
        prompts = get_new_prompts()
    
    return valid_samples
```

### 2.3 Token-Level Policy Gradient Loss

**核心思想**：使用**Token级**损失而非**序列级**。

**序列级损失 (GRPO)**：
$$L = -\sum_{i} r_i^{seq} \cdot A_i$$

其中 $r_i^{seq} = \exp(\sum_t \log\frac{\pi_\theta(y_t)}{\pi_{old}(y_t)})$

**Token级损失 (DAPO)**：
$$L = -\sum_{i} \sum_t r_{i,t}^{token} \cdot A_i$$

其中 $r_{i,t}^{token} = \frac{\pi_\theta(y_t)}{\pi_{old}(y_t)}$

**优势**：
- 更细粒度的信用分配
- 减少方差
- 更稳定的训练

### 2.4 Overlong Reward Shaping

**问题**：长回复可能超过最大长度限制，无法获得正确奖励。

**解决方案**：对过长回复给予**软惩罚**而非硬截断。

$$R_{shaped} = \begin{cases}
R_{original} & \text{if } |y| < L_{max} \\
R_{original} - \lambda \cdot (|y| - L_{max}) & \text{if } |y| \geq L_{max}
\end{cases}$$

---

## 3. DAPO完整算法

### 3.1 伪代码

```
算法: DAPO

输入: 策略模型 π_θ, 参考模型 π_ref, Prompt集合 D

重复:
  1. 动态采样:
     while 有效样本数 < 阈值:
       采样responses，计算rewards
       过滤全零prompts
       补充新prompts
  
  2. 计算优势:
     A_i = R_i - mean(R)  (Dr. GRPO风格)
  
  3. Token级PPO更新:
     for each token t:
       r_t = π_θ(y_t) / π_old(y_t)
       
       if A_i > 0:
         clipped_r = min(r_t, 1 + ε_high)
       else:
         clipped_r = max(r_t, 1 - ε_low)
       
       loss += -clipped_r * A_i
  
  4. 梯度更新:
     θ ← θ - α∇loss
```

### 3.2 超参数

| 参数 | 值 | 说明 |
|------|----|----|
| $\epsilon_{high}$ | 0.28 | 正优势时的上界 |
| $\epsilon_{low}$ | 0.2 | 负优势时的下界 |
| group_size | 8-16 | 每prompt采样数 |
| KL coef | 0.01 | KL惩罚系数 |

---

## 4. DAPO vs GRPO vs PPO

### 4.1 核心差异对比

| 特性 | PPO | GRPO | DAPO |
|------|-----|------|------|
| 基线来源 | 价值网络 | 组均值 | 组均值 |
| 裁剪方式 | 对称[1-ε, 1+ε] | 对称 | 解耦 |
| 无效样本处理 | 无 | 无 | 动态过滤 |
| 损失级别 | Token级 | 序列级 | Token级 |
| 过长处理 | 截断 | 截断 | Reward shaping |

### 4.2 公式对比

**PPO**:
$$L^{PPO} = -\min(r \cdot A, \text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A)$$

**GRPO**:
$$L^{GRPO} = -\min(r^{seq} \cdot A, \text{clip}(r^{seq}, 1-\epsilon, 1+\epsilon) \cdot A)$$

**DAPO**:
$$L^{DAPO} = -\sum_t \text{clip}^{decoupled}(r_t, A) \cdot A$$

---

## 5. 实验结果

### 5.1 AIME 2024基准

| 模型 | 方法 | 分数 |
|------|------|------|
| Qwen2.5-32B | SFT | ~20 |
| Qwen2.5-32B | GRPO | ~40 |
| Qwen2.5-32B | **DAPO** | **50** |

### 5.2 稳定性

DAPO在长CoT任务中显著减少熵坍缩，训练更稳定。

---

## 6. 本章总结

### 6.1 核心公式

| 组件 | 公式 |
|------|------|
| 解耦裁剪 | $\text{clip}(r, A>0 \to max, A<0 \to min)$ |
| Token级损失 | $-\sum_t r_t \cdot A$ |
| 动态采样 | 过滤 $\forall R_i = 0$ 的prompts |

### 6.2 DAPO的贡献

1. **解决熵坍缩**：Clip-Higher允许更多探索
2. **提高样本效率**：动态采样避免无效更新
3. **更细信用分配**：Token级损失
4. **开源**：完整代码和数据集公开

---

## 7. 开源实现参考

- **官方**: https://github.com/volcengine/verl (集成DAPO)
- **论文**: https://dapo-sia.github.io/
- **arXiv**: https://arxiv.org/abs/2505.14953

---

**下一章预告**：[第10章：GSPO与序列级优化](../10_GSPO/01_Theory_Derivation.md)
