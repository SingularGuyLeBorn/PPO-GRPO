# 第5章：近端策略优化 (Proximal Policy Optimization, PPO)

**论文信息**：
- **标题**：Proximal Policy Optimization Algorithms
- **作者**：John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov (OpenAI)
- **年份**：2017
- **arXiv**：1707.06347
- **PDF**：见 `papers/` 目录

**前置知识**：策略梯度定理（第2章）、REINFORCE（第3章）

---

## 0. 本章目标

PPO是**现代深度强化学习的标准算法**，被广泛应用于：
- OpenAI Five (Dota 2)
- ChatGPT训练 (RLHF)
- 机器人控制
- 各种LLM对齐任务

本章将：

1. 解释REINFORCE/TRPO的局限性，以及PPO如何解决这些问题
2. 详细推导**重要性采样 (Importance Sampling)** 的数学原理
3. 逐步推导**PPO-Clip目标函数**
4. 解释裁剪机制的直观含义和数学意义
5. 介绍完整的PPO算法流程

---

## 1. REINFORCE和TRPO的问题

### 1.1 REINFORCE的问题回顾

回忆第3章，REINFORCE的更新规则是：

$$\theta \leftarrow \theta + \alpha \nabla_\theta \log \pi_\theta(a|s) \cdot G_t$$

**问题1：On-Policy限制**

每次更新 $\theta$ 后，必须丢弃所有旧数据，重新采样。

**原因**：策略梯度公式中的期望 $\mathbb{E}_{\tau \sim \pi_\theta}[\ldots]$ 要求轨迹必须来自**当前策略** $\pi_\theta$。

**后果**：样本效率极低，需要大量环境交互。

**问题2：更新步长敏感**

- 步长太大 → 策略可能"跳"得太远，性能突然崩溃
- 步长太小 → 学习太慢

### 1.2 TRPO：一种解决方案

**信任区域策略优化 (Trust Region Policy Optimization, TRPO)** 通过限制策略更新的幅度来保证单调改进。

TRPO的优化问题：

$$\max_\theta \quad \mathbb{E}_{s \sim \rho^{\pi_{\text{old}}}} \left[ \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A^{\pi_{\text{old}}}(s, a) \right]$$

$$\text{s.t.} \quad D_{KL}\left(\pi_{\theta_{\text{old}}}(\cdot|s) \| \pi_\theta(\cdot|s)\right) \leq \delta$$

**逐项解释**：

1. $\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)}$：概率比（重要性权重）
2. $A^{\pi_{\text{old}}}(s, a)$：旧策略下的优势函数
3. $D_{KL}(\cdot \| \cdot)$：KL散度，衡量两个分布的差异
4. $\delta$：信任区域大小（超参数）

**TRPO的问题**：

- 求解带约束的优化问题需要二阶导数（Hessian矩阵）
- 实现复杂（共轭梯度、线搜索等）
- 计算代价高

### 1.3 PPO的动机

> **PPO的核心思想**：用简单的**裁剪 (Clipping)** 机制替代TRPO的KL约束，获得类似的效果但实现更简单。

---

## 2. 重要性采样 (Importance Sampling)

### 2.1 动机：复用旧数据

我们想用旧策略 $\pi_{\theta_{\text{old}}}$ 采集的数据来更新新策略 $\pi_\theta$。

**问题**：策略梯度公式要求 $\tau \sim \pi_\theta$，但我们只有 $\tau \sim \pi_{\theta_{\text{old}}}$。

**解决方案**：重要性采样。

### 2.2 重要性采样的数学原理

**基本定理**：如果我们想计算关于分布 $p$ 的期望，但只能从分布 $q$ 采样，可以使用：

$$\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\left[\frac{p(x)}{q(x)} f(x)\right]$$

**推导**：

$$\mathbb{E}_{x \sim p}[f(x)] = \int p(x) f(x) dx$$

$$= \int q(x) \cdot \frac{p(x)}{q(x)} \cdot f(x) dx$$

$$= \mathbb{E}_{x \sim q}\left[\frac{p(x)}{q(x)} f(x)\right]$$

**关键**：$\frac{p(x)}{q(x)}$ 称为**重要性权重 (Importance Weight)**。

### 2.3 应用到策略梯度

在策略梯度中：
- $p$ = 新策略 $\pi_\theta$
- $q$ = 旧策略 $\pi_{\theta_{\text{old}}}$

因此，我们可以用旧策略采集的数据来估计新策略的目标：

$$J(\theta) = \mathbb{E}_{(s,a) \sim \pi_{\theta_{\text{old}}}}\left[\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A^{\pi_{\theta_{\text{old}}}}(s, a)\right]$$

定义**概率比**：

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$$

则目标变为：

$$J(\theta) = \mathbb{E}_t\left[r_t(\theta) A_t\right]$$

### 2.4 重要性权重的问题

**问题**：当 $\pi_\theta$ 和 $\pi_{\theta_{\text{old}}}$ 差异很大时，$r_t(\theta)$ 可能变得非常大或非常小，导致：

1. **方差爆炸**：梯度估计不稳定
2. **策略崩溃**：一次大步更新可能使策略变得很差

**这就是PPO裁剪机制要解决的问题**。

---

## 3. PPO-Clip目标函数

### 3.1 核心公式

PPO的核心创新是**裁剪的代理目标 (Clipped Surrogate Objective)**：

$$L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t\right)\right]$$

**逐项解释**：

1. $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$：概率比

2. $A_t$：优势函数（通常用GAE估计）

3. $\text{clip}(r, 1-\epsilon, 1+\epsilon)$：将 $r$ 裁剪到 $[1-\epsilon, 1+\epsilon]$ 范围内

4. $\min(\cdot, \cdot)$：取两者的最小值

5. $\epsilon$：裁剪参数，通常设为 0.1 或 0.2

### 3.2 clip函数的定义

$$\text{clip}(r, 1-\epsilon, 1+\epsilon) = \begin{cases} 1-\epsilon & \text{if } r < 1-\epsilon \\ r & \text{if } 1-\epsilon \leq r \leq 1+\epsilon \\ 1+\epsilon & \text{if } r > 1+\epsilon \end{cases}$$

### 3.3 图解裁剪目标

![PPO裁剪目标函数](images/clipping_objective.png)

*图注：蓝线是原始目标 $r \cdot A$，红线是裁剪后的目标。当 $r$ 超出 $[1-\epsilon, 1+\epsilon]$ 范围时，梯度被"切断"，防止策略更新过大。灰色区域是"安全区"，策略可以在此范围内自由更新。*

### 3.4 为什么用min而不是直接clip？

**关键洞察**：$\min$ 的作用取决于 $A_t$ 的符号。

**情况1：$A_t > 0$（好动作）**

目标是**增大**动作的概率。

- 原始目标 $r \cdot A_t$ 希望 $r$ 越大越好
- 但 $\text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A_t$ 限制了 $r$ 最大只能是 $1+\epsilon$
- $\min$ 取两者较小值 = 裁剪后的值
- **效果**：$r > 1+\epsilon$ 时梯度消失，防止过度增大概率

**情况2：$A_t < 0$（坏动作）**

目标是**减小**动作的概率。

- 原始目标 $r \cdot A_t$ 希望 $r$ 越小越好（因为 $A_t < 0$）
- $\text{clip}$ 限制了 $r$ 最小只能是 $1-\epsilon$
- $\min$ 在 $A_t < 0$ 时取到的是较大（负得更少）的那个 = 裁剪后的值
- **效果**：$r < 1-\epsilon$ 时梯度消失，防止过度减小概率

**总结**：无论 $A_t$ 正负，$\min$ 都起到"保守更新"的作用。

### 3.5 信任区域视角

![PPO信任区域](images/trust_region.png)

*图注：蓝色曲线是旧策略 $\pi_{\text{old}}$，绿色曲线是新策略 $\pi_{\text{new}}$。阴影区域是两者的"信任区域"。PPO通过裁剪保证新策略不会偏离旧策略太远（$D_{KL} < \delta$）。*

---

## 4. 完整的PPO算法

### 4.1 PPO-Clip伪代码

```
算法: PPO-Clip

初始化:
  - 策略网络 π_θ
  - 价值网络 V_φ
  - 设置 ε = 0.2, γ = 0.99, λ = 0.95

重复 N 次迭代:
  1. 采集数据:
     使用当前策略 π_θ_old 采集 T 步数据
     存储 (s_t, a_t, r_t, s_{t+1}, log π_θ_old(a_t|s_t))
     
  2. 计算优势:
     使用 GAE 计算 Â_t
     计算目标价值 V_target = Â_t + V(s_t)
     
  3. 优化:
     for k = 1, 2, ..., K 次迭代:
       # 策略损失
       r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
       L_clip = min(r_t Â_t, clip(r_t, 1-ε, 1+ε) Â_t)
       L_π = -mean(L_clip)
       
       # 价值损失
       L_V = mean((V_φ(s_t) - V_target)²)
       
       # 熵正则化（鼓励探索）
       L_entropy = mean(Entropy(π_θ(·|s_t)))
       
       # 总损失
       L = L_π + c_1 * L_V - c_2 * L_entropy
       
       # 梯度更新
       θ, φ ← θ, φ - α * ∇L
     
  4. 更新旧策略:
     θ_old ← θ
```

### 4.2 关键超参数

| 参数 | 符号 | 典型值 | 说明 |
|------|------|--------|------|
| 裁剪系数 | $\epsilon$ | 0.1~0.2 | 控制策略更新范围 |
| 折扣因子 | $\gamma$ | 0.99 | 未来奖励的权重 |
| GAE参数 | $\lambda$ | 0.95 | 偏差-方差权衡 |
| 优化轮数 | $K$ | 3~10 | 每批数据的复用次数 |
| 价值系数 | $c_1$ | 0.5 | 价值损失的权重 |
| 熵系数 | $c_2$ | 0.01 | 熵正则化的权重 |

### 4.3 PPO vs REINFORCE vs TRPO

| 特性 | REINFORCE | TRPO | PPO |
|------|-----------|------|-----|
| 数据复用 | ✗ | ✓ | ✓ |
| 实现复杂度 | 简单 | 复杂 | 简单 |
| 稳定性 | 低 | 高 | 高 |
| 计算效率 | 低 | 低 | 高 |
| 需要二阶导数 | ✗ | ✓ | ✗ |

---

## 5. PPO在LLM中的应用 (RLHF)

### 5.1 RLHF流程概述

在ChatGPT等LLM的训练中，PPO用于**从人类反馈中学习 (RLHF)**：

1. **预训练**：语言模型在大规模语料上预训练
2. **SFT (Supervised Fine-Tuning)**：在人类标注的高质量数据上微调
3. **奖励模型训练**：训练一个模型来预测人类偏好
4. **PPO优化**：用PPO最大化奖励模型的输出

### 5.2 LLM-PPO的特殊考虑

- **KL散度惩罚**：额外添加 KL(π_θ || π_ref) 项，防止模型"偏离太远"
- **Value Head**：在LLM上添加一个价值头来估计 $V(s)$
- **Token-level vs Response-level**：奖励可以是整个回复级别的，也可以是token级别的

---

## 6. 本章总结

### 6.1 核心公式汇总

| 概念 | 公式 |
|------|------|
| 概率比 | $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ |
| PPO-Clip | $L = \mathbb{E}[\min(r_t A_t, \text{clip}(r_t, 1\pm\epsilon) A_t)]$ |
| 重要性采样 | $\mathbb{E}_{p}[f] = \mathbb{E}_{q}[\frac{p}{q} f]$ |

### 6.2 PPO的贡献

1. **简单高效**：只需一阶梯度，无需复杂约束求解
2. **稳定可靠**：裁剪机制保证策略不会剧烈变化
3. **样本高效**：可以多次复用同一批数据
4. **广泛适用**：从游戏到机器人到LLM

---

## 7. 开源实现参考

### 7.1 官方实现

- **OpenAI Baselines**: https://github.com/openai/baselines
- **Spinning Up**: https://spinningup.openai.com/

### 7.2 常用库

- **Stable-Baselines3**: https://github.com/DLR-RM/stable-baselines3
- **TRL (Transformer RL)**: https://github.com/huggingface/trl
- **CleanRL**: https://github.com/vwxyzjn/cleanrl

---

**下一章预告**：[第6章：RLHF与人类反馈对齐](../06_RLHF/01_Theory_Derivation.md)
