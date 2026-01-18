# 第1章：贝尔曼方程与MDP (Bellman Equation & MDP)

> "The Bellman Equation is the F=ma of Reinforcement Learning."

## 1. 马尔可夫决策过程 (MDP)

MDP 形式化了智能体 (Agent) 与环境 (Environment) 交互的过程。我们可以将其定义为一个五元组 $(S, A, P, R, \gamma)$：

- **$S$**: 状态空间 (State Space)
- **$A$**: 动作空间 (Action Space)
- **$P$**: 状态转移概率 $P(s'|s, a) = \mathbb{P}[S_{t+1}=s' | S_t=s, A_t=a]$
- **$R$**: 奖励函数 $R(s, a) = \mathbb{E}[R_{t+1} | S_t=s, A_t=a]$ (注意下标可以是 $t$ 或 $t+1$，本书沿用 Sutton 记法 $R_{t+1}$)
- **$\gamma$**: 折扣因子 (Discount Factor), $\gamma \in [0, 1]$

![image_placeholder: mdp_loop.png]
*(图注：Agent-Environment 交互循环)*

## 2. 价值函数 (Value Function)

为了评估一个策略 $\pi(a|s)$ 的好坏，我们引入"价值"的概念。

### 2.1 状态价值函数 $V_\pi(s)$
表示从状态 $s$ 出发，遵循策略 $\pi$ 能获得的期望回报 (Return) $G_t$：
$$ V_\pi(s) = \mathbb{E}_\pi [G_t | S_t = s] = \mathbb{E}_\pi [\sum_{k=0}^\infty \gamma^k R_{t+k+1} | S_t = s] $$

### 2.2 动作价值函数 $Q_\pi(s, a)$
表示从状态 $s$ 出发，执行动作 $a$，之后遵循策略 $\pi$ 能获得的期望回报：
$$ Q_\pi(s, a) = \mathbb{E}_\pi [G_t | S_t = s, A_t = a] $$

## 3. 贝尔曼方程 (Bellman Equation)

贝尔曼方程的核心思想是**递归**：当前的价值 = 即时奖励 + 折扣后的未来价值。

### 3.1 贝尔曼期望方程 (Bellman Expectation Equation)
展开期望，我们可以得到：

**$V_\pi$ 的递归形式**:
$$ V_\pi(s) = \sum_{a \in A} \pi(a|s) \left( R(s, a) + \gamma \sum_{s' \in S} P(s'|s, a) V_\pi(s') \right) $$

**$Q_\pi$ 的递归形式**:
$$ Q_\pi(s, a) = R(s, a) + \gamma \sum_{s' \in S} P(s'|s, a) \sum_{a' \in A} \pi(a'|s') Q_\pi(s', a') $$

### 3.2 2-Step Lookahead 图解

![image_placeholder: backup_diagram.png]
*(图注：贝尔曼备份图。空心圆代表状态 s，实心圆代表动作节点 (s,a)。信息从 s' 回流到 s)*

## 4. 贝尔曼最优方程 (Bellman Optimality Equation)

当我们寻找最优策略 $\pi^*$ 时，价值函数达到最大值 $V^*(s) = \max_\pi V_\pi(s)$。此时，$\sum$ 变成了 $\max$。

$$ V^*(s) = \max_{a \in A} \left( R(s, a) + \gamma \sum_{s' \in S} P(s'|s, a) V^*(s') \right) $$

$$ Q^*(s, a) = R(s, a) + \gamma \sum_{s' \in S} P(s'|s, a) \max_{a' \in A} Q^*(s', a') $$

这个非线性方程是 Q-Learning 和 DQN 的理论基础。

---
**核心公式总结**:
$$ V_\pi(s) = \mathbb{E}[R_{t+1} + \gamma V_\pi(S_{t+1}) | S_t=s] $$
$$ Q^*(s,a) = \mathbb{E}[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') | S_t=s, A_t=a] $$
