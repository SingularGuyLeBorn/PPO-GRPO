# 第0章：测度论与概率空间基础 (Measure Theory & Probability Space)

> "In God we trust; all others must bring data." — W. Edwards Deming
> (在测度论中，"data" 就是 $\sigma$-代数中的信息)

## 1. 为什么我们需要测度论？

在初级强化学习教程中，我们通常假设状态空间 $S$ 是有限的（Discrete），例如 GridWorld。此时，期望仅仅是求和：
$$ \mathbb{E}[X] = \sum_{x} x P(X=x) $$

然而，在现实世界（如机器人控制、自动驾驶）中，状态空间往往是连续的（Continuous）。此时，求和变成了积分：
$$ \mathbb{E}[X] = \int x p(x) dx $$

更严格地，为了处理各种奇异情况（如狄拉克分布），我们需要统一的数学语言——**测度论 (Measure Theory)**。

![image_placeholder: discrete_vs_continuous_mapping.png]
*(图注：左侧为有限离散状态，右侧为连续状态空间，展示了求和到积分的过渡)*

## 2. 概率空间的三位一体 $(\Omega, \mathcal{F}, P)$

一个标准的概率空间由三个要素组成：

### 2.1 样本空间 $\Omega$ (Sample Space)
所有可能结果的集合。例如，投掷硬币 $\Omega = \{H, T\}$，或者机器人关节角度 $\Omega = [0, 2\pi)$。

### 2.2 $\sigma$-代数 $\mathcal{F}$ (Sigma-Algebra)
事件的集合，代表了我们可以"测量"或"知道"的信息。
必须满足三个公理：
1. $\Omega \in \mathcal{F}$
2. 若 $A \in \mathcal{F}$，则 $A^c \in \mathcal{F}$ (封闭性)
3. 若 $A_1, A_2, ... \in \mathcal{F}$，则 $\cup A_i \in \mathcal{F}$ (可数并封闭)

**直观理解**：$\mathcal{F}$ 定义了观测的分辨率。如果我们无法区分两个状态，它们就不在大致的 $\sigma$-代数中分离。

![image_placeholder: sigma_algebra_filtration.png]
*(图注：随着时间 $t$ 增加，$\mathcal{F}_t$（Filtration）不断变大，我们掌握的信息越来越多)*

### 2.3 概率测度 $P$ (Probability Measure)
将事件映射到 $[0, 1]$ 的函数。满足 $P(\Omega)=1$ 和可列可加性。

## 3. 随机变量 (Random Variable)

随机变量 $X$ 实际上是一个**函数**，将样本空间 $\Omega$ 映射到实数轴 $\mathbb{R}$：
$$ X: \Omega \rightarrow \mathbb{R} $$

关键条件：$X$ 必须是**可测的 (Measurable)**。这意味着对于任何实数区间的原像，都必须属于 $\mathcal{F}$。

$$ \forall B \in \mathcal{B}(\mathbb{R}), \{ \omega : X(\omega) \in B \} \in \mathcal{F} $$

## 4. 期望与勒贝格积分 (Lebesgue Integral)

在 RL 中，价值函数 $V(s)$ 本质上是一个条件期望。
$$ V(s) = \mathbb{E}[G_t | S_t = s] $$

在测度论视角下，期望是勒贝格积分：
$$ \mathbb{E}[X] = \int_{\Omega} X(\omega) dP(\omega) $$

这统一了离散和连续的情况，是后续推导贝尔曼方程和策略梯度定理的基石。

---
**核心公式总结**:
$$ P(\bigcup_{i=1}^{\infty} A_i) = \sum_{i=1}^{\infty} P(A_i) \quad (\text{if } A_i \cap A_j = \emptyset) $$
$$ \mathbb{E}[X] = \int x dF(x) $$
