# GRPO家族算法对比

本文档汇总GRPO及其所有变体的**核心公式差异**，使用颜色标注区别。

> **阅读提示**：公式中 <span style="color:red">**红色**</span> 部分表示与原始GRPO的**关键差异**。

---

## 1. 核心损失函数对比

### 1.1 原始GRPO (DeepSeek)

$$L^{GRPO} = -\mathbb{E}\left[\min\left(r \cdot A, \text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

其中优势：$A_i = \frac{R_i - \bar{R}}{\sigma_R}$

📄 详见：[08_GRPO/01_Theory_Derivation.md](./01_Theory_Derivation.md)

---

### 1.2 Dr. GRPO (移除标准差归一化)

$$L^{Dr.GRPO} = -\mathbb{E}\left[\min\left(r \cdot A, \text{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

其中优势：$A_i = R_i - \bar{R}$ <span style="color:red">**（无 $\div\sigma_R$）**</span>

**差异说明**：
| 原始GRPO | Dr. GRPO |
|----------|----------|
| $A = (R - \bar{R}) / \sigma$ | $A = R - \bar{R}$ <span style="color:red">✗ 无归一化</span> |

**改进原因**：当所有奖励相近时，$\sigma \to 0$ 导致优势爆炸。

---

### 1.3 DAPO (ByteDance)

$$L^{DAPO} = -\sum_t \text{clip}^{decoupled}(r_t, A) \cdot A$$

**与GRPO的差异**：

| 方面 | GRPO | DAPO |
|------|------|------|
| 裁剪 | $\text{clip}(r, 1-\epsilon, 1+\epsilon)$ | <span style="color:red">$A>0: \min(r, 1+\epsilon_{high})$<br>$A<0: \max(r, 1-\epsilon_{low})$</span> |
| 损失级别 | 序列级 | <span style="color:red">Token级 $\sum_t$</span> |
| 参数 | $\epsilon=0.2$ | <span style="color:red">$\epsilon_{high}=0.28, \epsilon_{low}=0.2$</span> |

📄 详见：[09_DAPO/01_Theory_Derivation.md](../09_DAPO/01_Theory_Derivation.md)

---

### 1.4 GSPO (Qwen3)

$$L^{GSPO} = -\mathbb{E}\left[\min\left(r^{seq} \cdot A, \text{clip}(r^{seq}, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

**与GRPO的差异**：

| 方面 | GRPO | GSPO |
|------|------|------|
| 比率计算 | $r = \prod_t r_t$ (token级乘积) | <span style="color:red">$r = \exp(\sum_t \log r_t)$ (序列级)</span> |
| 裁剪级别 | Token级裁剪后乘积 | <span style="color:red">序列级直接裁剪</span> |

**公式并排对比**：

```
GRPO:  r = ∏ᵢ (π_θ(yₜ) / π_old(yₜ))     → 可能爆炸 ⚠️
GSPO:  r = exp(Σₜ log π_θ - Σₜ log π_old)  → 数值稳定 ✓
```

📄 详见：[10_GSPO/01_Theory_Derivation.md](../10_GSPO/01_Theory_Derivation.md)

---

### 1.5 GMPO (几何均值)

$$L^{GMPO} = -\mathbb{E}\left[\min\left(r^{geo} \cdot A, \text{clip}(r^{geo}, 1-\epsilon, 1+\epsilon) \cdot A\right)\right]$$

其中：$r^{geo} = \left(\prod_t r_t\right)^{1/T}$ <span style="color:red">**（取T次方根）**</span>

**与GRPO的差异**：

| 方面 | GRPO | GMPO |
|------|------|------|
| 比率 | $r = \prod_t r_t$ | <span style="color:red">$r = (\prod_t r_t)^{1/T}$</span> |
| 特点 | 乘积可能爆炸 | <span style="color:red">几何均值更稳定</span> |

---

## 2. 优势函数对比

| 算法 | 优势公式 | 归一化 |
|------|----------|--------|
| GRPO | $A = (R - \bar{R}) / \sigma$ | ✓ 标准差 |
| Dr-GRPO | $A = R - \bar{R}$ | <span style="color:red">✗ 无</span> |
| DAPO | $A = R - \bar{R}$ | <span style="color:red">✗ 无</span> |
| GSPO | $A = (R - \bar{R}) / \sigma$ | ✓ 标准差 |
| GMPO | $A = (R - \bar{R}) / \sigma$ | ✓ 标准差 |

---

## 3. 裁剪机制对比

### 并排公式

```diff
GRPO:   clip(r, 1-ε, 1+ε)           # 对称裁剪
DAPO:   A>0: min(r, 1+ε_high)       # 正优势只裁上界
        A<0: max(r, 1-ε_low)        # 负优势只裁下界
GSPO:   clip(r_seq, 1-ε, 1+ε)       # 序列级裁剪
```

### 示意图

| 算法 | 正优势 ($A>0$) | 负优势 ($A<0$) |
|------|---------------|---------------|
| GRPO/GSPO | $[1-\epsilon, 1+\epsilon]$ | $[1-\epsilon, 1+\epsilon]$ |
| DAPO | $(-\infty, 1+\epsilon_{high}]$ <span style="color:red">无下界</span> | $[1-\epsilon_{low}, +\infty)$ <span style="color:red">无上界</span> |

---

## 4. 训练特性对比

| 算法 | MoE稳定性 | 长CoT稳定性 | 计算开销 | 核心改进 |
|------|-----------|-------------|----------|----------|
| GRPO | 中 | 中 | 低 | 组均值基线 |
| Dr-GRPO | 中 | 高 | 低 | 移除std归一化 |
| DAPO | 中 | 高 | 低 | 解耦裁剪 |
| GSPO | <span style="color:green">**高**</span> | 高 | 低 | 序列级优化 |
| GMPO | 高 | 高 | 低 | 几何均值 |

---

## 5. 实验结果对比 (AIME 2024)

| 模型基座 | SFT | GRPO | DAPO | GSPO |
|----------|-----|------|------|------|
| Qwen2.5-32B | ~20 | ~40 | **50** | - |
| Qwen3-* | - | - | - | **官方采用** |

---

## 6. 选择建议

| 场景 | 推荐算法 | 原因 |
|------|----------|------|
| 标准LLM对齐 | GRPO / Dr-GRPO | 简单高效 |
| MoE模型 | GSPO | 序列级裁剪更稳定 |
| 长CoT推理 | DAPO | 解耦裁剪防止熵坍缩 |
| 一般场景 | Dr-GRPO | 移除std更稳定 |

---

## 7. 参考链接

- [GRPO理论](./01_Theory_Derivation.md)
- [DAPO理论](../09_DAPO/01_Theory_Derivation.md)
- [GSPO理论](../10_GSPO/01_Theory_Derivation.md)
