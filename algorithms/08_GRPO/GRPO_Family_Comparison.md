# GRPO 家族算法对比

本文档对比GRPO及其所有主要变体的核心公式差异。

> **阅读指南**：公式中<span style="color:red">红色</span>部分表示与原始GRPO的**关键差异**。

---

## 1. 算法总览

| 算法 | 来源 | 核心改进 | 详细文档 |
|------|------|----------|----------|
| GRPO | DeepSeek (2024) | 组均值基线 | [01_Theory_Derivation.md](01_Theory_Derivation.md) |
| Dr-GRPO | - | 移除std归一化 | [01_Theory_Derivation.md](01_Theory_Derivation.md#3-标准差归一化争议-dr-grpo) |
| DAPO | ByteDance (2025) | 解耦裁剪+动态采样 | [../09_DAPO/01_Theory_Derivation.md](../09_DAPO/01_Theory_Derivation.md) |
| GSPO | Qwen3 (2025) | 序列级优化 | [../10_GSPO/01_Theory_Derivation.md](../10_GSPO/01_Theory_Derivation.md) |
| GMPO | ICLR 2026 | 几何均值 | 待补充 |

---

## 2. 优势估计公式对比

### 2.1 原始GRPO

$$A_i = \frac{R_i - \bar{R}}{\sigma_R + \epsilon}$$

**公式解读**：
- $R_i$：第 $i$ 个response的奖励
- $\bar{R}$：组内均值（基线）
- $\sigma_R$：组内标准差（归一化）
- $\epsilon$：数值稳定项

---

### 2.2 Dr-GRPO

$$A_i = R_i - \bar{R}$$

**与GRPO的区别**：

| GRPO | Dr-GRPO |
|------|---------|
| $A_i = \frac{R_i - \bar{R}}{\sigma_R + \epsilon}$ | $A_i = R_i - \bar{R}$ |
| 除以标准差 | <span style="color:red">**移除标准差归一化**</span> |

**为什么改？**
- 当所有奖励相近时，$\sigma_R \to 0$，导致优势爆炸
- 移除归一化后更稳定

---

## 3. 损失函数公式对比

### 3.1 GRPO损失

$$L^{GRPO} = -\mathbb{E}\left[\min\left(r \cdot A, \text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

---

### 3.2 DAPO损失 (解耦裁剪)

$$L^{DAPO} = -\mathbb{E}\left[\text{clip}^{DAPO}(r, A) \cdot A\right]$$

其中解耦裁剪：

$$\text{clip}^{DAPO}(r, A) = \begin{cases}
\min(r, 1+\epsilon_{high}) & \text{if } A > 0 \\
\max(r, 1-\epsilon_{low}) & \text{if } A < 0
\end{cases}$$

**与GRPO的区别**：

| 特性 | GRPO | DAPO |
|------|------|------|
| 裁剪方式 | $\text{clip}(r, 1-\epsilon, 1+\epsilon)$ | <span style="color:red">**解耦裁剪**</span> |
| 正优势 | 双边裁剪 $[0.8, 1.2]$ | <span style="color:red">只裁上界 $[\text{无}, 1.28]$</span> |
| 负优势 | 双边裁剪 $[0.8, 1.2]$ | <span style="color:red">只裁下界 $[0.8, \text{无}]$</span> |
| 损失级别 | 序列级 | <span style="color:red">**Token级**</span> |

**公式对比（颜色标注差异）**：

> **GRPO**：$L = -\min(r \cdot A, \text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A)$
>
> **DAPO**：$L = -\text{clip}^{<span style="color:red">DAPO</span>}(r, A) \cdot A$，其中 $\epsilon_{high} = <span style="color:red">0.28</span> > \epsilon_{low} = 0.2$

---

### 3.3 GSPO损失 (序列级)

$$L^{GSPO} = -\mathbb{E}\left[\min\left(r^{seq} \cdot A, \text{clip}(r^{seq}, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

**与GRPO的区别**：

| 特性 | GRPO | GSPO |
|------|------|------|
| 概率比计算 | $r = \prod_t r_t$（Token级乘积） | <span style="color:red">$r = \exp(\sum_t \log r_t)$（序列级）</span> |
| 裁剪位置 | Token级裁剪后相乘 | <span style="color:red">序列级直接裁剪</span> |
| 数值稳定性 | 可能爆炸 $10^{-10}$ 到 $10^{10}$ | <span style="color:red">有界</span> |

**公式对比（颜色标注差异）**：

> **GRPO**：$r = \prod_t \frac{\pi_\theta(y_t)}{\pi_{old}(y_t)}$ （乘积可能溢出）
>
> **GSPO**：$r = \exp\left(<span style="color:red">\sum_t</span> \log\pi_\theta(y_t) - <span style="color:red">\sum_t</span> \log\pi_{old}(y_t)\right)$ （log空间求和）

---

## 4. 关键差异速查表

| 算法 | 优势归一化 | 裁剪方式 | 损失级别 | 采样策略 | 参考模型 |
|------|:----------:|:--------:|:--------:|:--------:|:--------:|
| GRPO | ✓ (/ std) | 双边对称 | 序列级 | 固定 | ✓ |
| Dr-GRPO | <span style="color:red">✗</span> | 双边对称 | 序列级 | 固定 | ✓ |
| DAPO | ✗ | <span style="color:red">解耦</span> | <span style="color:red">Token级</span> | <span style="color:red">动态</span> | ✓ |
| GSPO | ✓ | 双边对称 | <span style="color:red">序列级裁剪</span> | 固定 | ✓ |
| GMPO | ✓ | 双边对称 | <span style="color:red">几何均值</span> | 固定 | ✓ |

---

## 5. 核心公式并排对比

### 5.1 概率比计算

```
┌─────────────────────────────────────────────────────────────────────┐
│  GRPO (Token级乘积)                                                  │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  r = ∏ᵗ (π_θ(yₜ) / π_old(yₜ))                                │  │
│  │      ↑                                                        │  │
│  │   Token级相乘 → 可能方差爆炸                                    │  │
│  └───────────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────────┤
│  GSPO (序列级)                                                       │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  r = exp( Σᵗ log π_θ(yₜ) - Σᵗ log π_old(yₜ) )                │  │
│  │           ↑                                                   │  │
│  │        Log空间求和 → 数值稳定                                   │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.2 裁剪机制

```
┌─────────────────────────────────────────────────────────────────────┐
│  GRPO/PPO (对称裁剪)                                                 │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  clip(r, 1-ε, 1+ε)                                            │  │
│  │                                                               │  │
│  │  ──────[====== r ======]──────                                │  │
│  │       0.8            1.2                                      │  │
│  │        ↑              ↑                                       │  │
│  │     下界            上界  (相同的ε=0.2)                         │  │
│  └───────────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────────┤
│  DAPO (解耦裁剪)                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  A > 0 时: clip(r, max=1.28)   只裁上界                        │  │
│  │  ←←←←←←←←←←[=========== r ===========]X                       │  │
│  │                                      1.28                     │  │
│  │                                                               │  │
│  │  A < 0 时: clip(r, min=0.8)    只裁下界                        │  │
│  │            X[=========== r ===========]→→→→→→→→→→             │  │
│  │           0.8                                                 │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 6. 选择建议

| 场景 | 推荐算法 | 原因 |
|------|----------|------|
| 一般LLM对齐 | GRPO/Dr-GRPO | 简单有效 |
| 长CoT推理 | DAPO | 解决熵坍缩 |
| MoE模型 | GSPO | 序列级更稳定 |
| 数学推理 | DAPO + 验证器奖励 | AIME 50分验证 |

---

## 7. 参考文献

| 算法 | 论文 | arXiv |
|------|------|-------|
| GRPO | DeepSeekMath | 2402.03300 |
| DAPO | DAPO: An Open-Source LLM RL System | 2505.14953 |
| GSPO | Group Sequence Policy Optimization | 2507.18071 |
| GMPO | Geometric-Mean Policy Optimization | 待发布 |
