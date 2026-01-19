# 强化学习的数学原理 - 从贝尔曼方程到 GRPO
# Mathematical Principles of Reinforcement Learning - From Bellman Equation to GRPO

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Status](https://img.shields.io/badge/status-active-green)

## 0. 概览 (Overview)

本项目致力于构建一个**全面、深入且代码优先 (Code-First)** 的 LLM 强化学习知识库。从最基础的测度论和各种 RL 算法，一直延伸到 DeepSeek、NVIDIA 等业界最前沿的对齐技术。

**核心原则**:
1.  **Code-First**: 每一个数学公式都有对应的 Python 代码实现。
2.  **No Hand-Waving**: 对核心定理提供详尽的数学推导，不跳过关键步骤。
3.  **Modern**: 覆盖 2024-2025 年最新的 LLM Alignment 算法 (GRPO, KTO, SimPO)。
4.  **Structured**: 每个算法章节均包含标准的 4 部分内容：
    *   `01_Theory_Derivation.md`: 详尽的数学推导。
    *   `02_Implementation.py`: 极简的 Torch 核心代码实现。
    *   `03_Theory_Practice_Link.md`: 理论与代码的逐行映射解析。
    *   `04_Content.ipynb`: 交互式可视化与实验。

---

## 1. 目录 (Table of Contents)

### 第一部分：基础理论 (Foundations)
- [第0章: 测度论与概率空间](./algorithms/00_Foundations/01_Theory_Derivation.md) (Measure Theory)
- [第1章: 贝尔曼方程与MDP](./algorithms/01_Bellman_Equation/01_Theory_Derivation.md) (Bellman Equation)
- [第2章: 策略梯度定理](./algorithms/02_Policy_Gradient/01_Theory_Derivation.md) (Policy Gradient Theorem)

### 第二部分：经典算法 (Classic RL)
- [第3章: REINFORCE (Monte Carlo PG)](./algorithms/03_Classic_REINFORCE/01_Theory_Derivation.md)
- [第4章: TRPO (Trust Region Policy Optimization)](./algorithms/04_TRPO/01_Theory_Derivation.md)
- [第5章: PPO (Proximal Policy Optimization)](./algorithms/05_PPO/01_Theory_Derivation.md)
- [第6章: Actor-Critic (A2C/A3C)](./algorithms/06_Actor_Critic/01_Theory_Derivation.md)

### 第三部分：偏好优化 (Preference Optimization)
- [第7章: DPO (Direct Preference Optimization)](./algorithms/07_DPO/01_Theory_Derivation.md)
- [第14章: IPO (Identity Preference Optimization)](./algorithms/14_IPO/01_Theory_Derivation.md) - *防止 DPO 过拟合*
- [第13章: SimPO (Simple Preference Optimization)](./algorithms/13_SimPO/01_Theory_Derivation.md) - *无 Reference 高效训练*
- [第11章: ORPO (Odds Ratio Preference Optimization)](./algorithms/11_ORPO/01_Theory_Derivation.md) - *无 Reference 一阶段对齐*
- [第15章: KTO (Kahneman-Tversky Optimization)](./algorithms/15_KTO/01_Theory_Derivation.md) - *非成对 (Unpaired) 数据利用*
- [第20章: RLHF Pipeline (PPO Implementation)](./algorithms/20_RLHF_Pipeline/01_Theory_Derivation.md) - *工业界标准流水线*

### 第四部分：组相对优化 (Group Relative Optimization)
*DeepSeek & Qwen Advanced Alignments*
- [第8章: GRPO (Group Relative Policy Optimization)](./algorithms/08_GRPO/01_Theory_Derivation.md) - *DeepSeek-Math / R1 核心科技*
- [第9章: DAPO (Decoupled Advantage Policy Optimization)](./algorithms/09_DAPO/01_Theory_Derivation.md)
- [第10章: GSPO (Group Score Policy Optimization)](./algorithms/10_GSPO/01_Theory_Derivation.md)
- [第12章: RLOO (Reinforce Leave-One-Out)](./algorithms/12_RLOO/01_Theory_Derivation.md) - *GRPO 的强力 Baseline*
- [第16章: GMPO (Geometric Mean Policy Optimization)](./algorithms/16_GMPO/01_Theory_Derivation.md) - *使用几何平均基线*

### 第五部分：前沿探索 (Advanced Frontiers)
- [第17章: GDPO / SteerLM (Guided Distribution)](./algorithms/17_GDPO/01_Theory_Derivation.md) - *NVIDIA 多维属性引导*
- [第18章: GHPO (Guided Hybrid Policy Optimization)](./algorithms/18_GHPO/01_Theory_Derivation.md) - *混合 SFT Loss 防止遗忘*
- [第19章: JustRL / LIMA (Minimalist Alignment)](./algorithms/19_JustRL/01_Theory_Derivation.md) - *极简主义对齐哲学*
- [第21章: RL Scaling Laws (The Art of Scaling)](./algorithms/21_RL_Scaling/01_Theory_Derivation.md) - *Meta 2025 缩放定律*

### 特别篇：横向对比 (Comparisons)
- [GRPO 家族全家桶对比](./algorithms/08_GRPO/GRPO_Family_Comparison.md)
- [DPO 家族全家桶对比](./algorithms/99_Family_Comparisons/DPO_Family.md)

---

## 2. 快速开始 (Usage)

### 2.1 环境配置 (使用 uv - 推荐)
本项目推荐使用 [uv](https://github.com/astral-sh/uv) 进行极速环境配置。

```bash
# 1. 安装 uv (Windows)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. 创建虚拟环境
uv venv .venv

# 3. 激活环境 (Windows Powershell)
.venv\Scripts\activate

# 4. 安装依赖 (极速模式)
uv pip install -r requirements.txt
```

### 2.2 传统 pip 配置
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2.2 运行示例
每个章节目录下都有独立的 `02_Implementation.py`，可以直接运行：

```bash
# 运行 GRPO 示例
python algorithms/08_GRPO/02_Implementation.py

# 运行 PPO 示例
python algorithms/05_PPO/02_Implementation.py
```

---

## 3. 致谢 (Acknowledgement)

感谢 DeepMind, OpenAI, DeepSeek, NVIDIA, Alibaba Qwen 等团队开源的优秀论文与代码。本项目站在巨人的肩膀上，旨在让这些复杂的数学原理更加平易近人。
