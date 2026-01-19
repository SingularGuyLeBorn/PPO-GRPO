# 强化学习的数学原理 - 从贝尔曼方程到 GRPO
# Mathematical Principles of Reinforcement Learning: From Bellman Equation to GRPO

<div align="center">

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Status](https://img.shields.io/badge/Status-Active-success)
![DeepSeek](https://img.shields.io/badge/DeepSeek-R1-purple)
![LLM](https://img.shields.io/badge/LLM-Alignment-orange)
![RL](https://img.shields.io/badge/Task-Reinforcement_Learning-green)
![Math](https://img.shields.io/badge/Focus-Math_Derivation-lightgrey)
![Documentation](https://img.shields.io/badge/Docs-Bilingual-yellow)
![Love](https://img.shields.io/badge/Made_with-Love-pink)

</div>

---

## 📅 序言：站在 2026 回望 (Motivation)

> "The explosion of Post-Training RL in 2025 has settled into the bedrock of history."

随着 2025 年的落幕，由 **DeepSeek R1** 带火的大模型后训练 (Post-Training) 狂潮已逐渐沉淀为业界的共识。站在 2026 年的开端回望过去这一年，我们见证了强化学习 (RL) 从“炼丹术”蜕变为大模型逻辑推理的“发动机”。这也许多年后会被视为 AGI 诞生的前夜。

本项目旨在以 **代码优先 (Code-First)** 的视角，对这一波澜壮阔的技术演进做一个浅显但系统的总结。从最古老的贝尔曼方程，到 2025 年巅峰的 GRPO 与 Scaling Laws，我们试图用数学的语言，记录下人类智慧闪耀的瞬间。

As the curtain falls on 2025, the explosion of **Post-Training RL**, ignited by **DeepSeek R1**, has settled into the bedrock of the industry. Standing at the dawn of 2026 and looking back, we witnessed the metamorphosis of Reinforcement Learning (RL) from "Alchemy" into the "Engine" of LLM logical reasoning. This era might well be remembered as the eve of AGI.

This project aims to provide a systematical summary of this magnificent technological evolution from a **Code-First** perspective. From the ancient Bellman Equation to the pinnacle of GRPO and Scaling Laws in 2025, we attempt to record these moments of human brilliance in the language of mathematics.

---

## 📚 目录 (Table of Contents)

### 第一部分：基础理论 (Part I: Foundations)
- [**第0章: 测度论与概率空间 (Measure Theory)**](./algorithms/00_Foundations/01_Theory_Derivation.md)
- [**第1章: 贝尔曼方程与MDP (Bellman Equation)**](./algorithms/01_Bellman_Equation/01_Theory_Derivation.md)
- [**第2章: 策略梯度定理 (Policy Gradient Theorem)**](./algorithms/02_Policy_Gradient/01_Theory_Derivation.md)

### 第二部分：经典算法 (Part II: Classic RL)
- [**第3章: REINFORCE**](./algorithms/03_Classic_REINFORCE/01_Theory_Derivation.md) - *The Monte Carlo PG*
- [**第4章: TRPO**](./algorithms/04_TRPO/01_Theory_Derivation.md) - *Trust Region Policy Optimization*
- [**第5章: PPO**](./algorithms/05_PPO/01_Theory_Derivation.md) - *Proximal Policy Optimization*
- [**第6章: Actor-Critic**](./algorithms/06_Actor_Critic/01_Theory_Derivation.md) - *Variance Reduction*

### 第三部分：偏好优化 (Part III: Preference Optimization)
- [**第7章: DPO**](./algorithms/07_DPO/01_Theory_Derivation.md) - *Direct Preference Optimization*
- [**第14章: IPO**](./algorithms/14_IPO/01_Theory_Derivation.md) - *Identity PO (Regression)*
- [**第13章: SimPO**](./algorithms/13_SimPO/01_Theory_Derivation.md) - *Reference-Free Efficient Training*
- [**第11章: ORPO**](./algorithms/11_ORPO/01_Theory_Derivation.md) - *Odds Ratio PO*
- [**第15章: KTO**](./algorithms/15_KTO/01_Theory_Derivation.md) - *Unpaired Data Optimization*
- [**第20章: RLHF Pipeline**](./algorithms/20_RLHF_Pipeline/01_Theory_Derivation.md) - *Industry Standard PPO*

### 第四部分：组相对优化 (Part IV: Group Relative Optimization)
*The DeepSeek & Qwen Paradigm*
- [**第8章: GRPO**](./algorithms/08_GRPO/01_Theory_Derivation.md) - *DeepSeek-Math Core*
- [**第9章: DAPO**](./algorithms/09_DAPO/01_Theory_Derivation.md) - *Decoupled Advantage*
- [**第10章: GSPO**](./algorithms/10_GSPO/01_Theory_Derivation.md) - *Group Sequence PO*
- [**第12章: RLOO**](./algorithms/12_RLOO/01_Theory_Derivation.md) - *REINFORCE Leave-One-Out*
- [**第16章: GMPO**](./algorithms/16_GMPO/01_Theory_Derivation.md) - *Geometric Mean Baseline*

### 第五部分：前沿探索 (Part V: Frontiers of 2026)
- [**第17章: GDPO / SteerLM**](./algorithms/17_GDPO/01_Theory_Derivation.md) - *Attribute Steering*
- [**第18章: GHPO**](./algorithms/18_GHPO/01_Theory_Derivation.md) - *Hybrid SFT-RL*
- [**第19章: JustRL**](./algorithms/19_JustRL/01_Theory_Derivation.md) - *Minimalist Recipe (2512.16649)*
- [**第21章: RL Scaling Laws**](./algorithms/21_RL_Scaling/01_Theory_Derivation.md) - *Meta 2025 The Art of Scaling*

### 第六部分：推理时代 (Part VI: The Reasoning Era 2025-2026)
- [**第22章: LitePPO**](./algorithms/22_LitePPO/01_Theory_Derivation.md) - *Efficient Advantage Norm (Tricks or Traps)*
- [**第23章: RLVR (Reinforcement Learning from Verifiable Rewards)**](./algorithms/23_RLVR/01_Theory_Derivation.md) - *The Secret of DeepSeek R1*
- [**第24章: OREO (Offline Reasoning Optimization)**](./algorithms/24_OREO/01_Theory_Derivation.md) - *Solving Sparse Rewards*
- [**第25章: COCONUT (Chain of Continuous Thought)**](./algorithms/25_COCONUT/01_Theory_Derivation.md) - *Latent Space Reasoning*

---

## 🚀 快速开始 (Quick Start)

### 环境配置 (Using uv)
We recommend using **uv** for lightning-fast setup.

```bash
# 1. Install uv
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Create Virtual Env
uv venv .venv

# 3. Activate (Windows)
.venv\Scripts\activate

# 4. Install Dependencies
uv pip install -r requirements.txt
```

### 运行示例 (Run Examples)
每个章节均包含标准的 **4-File Structure**：
Each chapter follows a standard 4-file structure:
1. `01_Theory_Derivation.md` (Math/数学)
2. `02_Implementation.py` (Code/代码)
3. `03_Theory_Practice_Link.md` (Correlation/映射)
4. `04_Content.ipynb` (Visualization/交互)

```bash
# Example: Run GRPO Implementation
python algorithms/08_GRPO/02_Implementation.py

# Example: Run PPO Implementation
python algorithms/05_PPO/02_Implementation.py
```

---

## ✨ 结语 (Epilogue)

数学是宇宙的通用语言，而代码是这门语言的载体。
希望这个仓库能成为你探索 AGI 的一块垫脚石。

> **"Ad astra per aspera. Our journey is the sea of stars."**
>
> **"循此苦旅，以达星辰。我们的征途是星辰大海。"**

---

<div align="center">
    Made with ❤️ by the Antigravity Team, 2026.
</div>
