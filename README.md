# 强化学习的数学原理 - 从贝尔曼方程到 GRPO
# Mathematical Principles of Reinforcement Learning: From Bellman Equation to GRPO

<div align="center">

![License](https://img.shields.io/badge/LICENSE-MIT-blue?style=for-the-badge&logo=appveyor)
![Python](https://img.shields.io/badge/PYTHON-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PYTORCH-2.0%2B-red?style=for-the-badge&logo=pytorch&logoColor=white)
![DeepSeek](https://img.shields.io/badge/DEEPSEEK-R1-purple?style=for-the-badge&logo=openai&logoColor=white)
![Status](https://img.shields.io/badge/STATUS-ACTIVE-success?style=for-the-badge)

<br>
</div>

**[ 🚀 Interactive Portal ](./index.html)** • [理论推导 Theory] • [源码实现 Code] • [哲学思考 Philosophy]

---

## 📅 序言：站在 2026 回望 (Motivation)

> **"Ad astra per aspera. Our journey is the sea of stars."**  
> **"循此苦旅，以达星辰。我们的征途是星辰大海。"**

随着 2025 年的落幕，由 **DeepSeek R1** 带火的大模型后训练 (Post-Training) 狂潮已逐渐沉淀为业界的共识。站在 2026 年的开端回望过去这一年，我们见证了强化学习 (RL) 从“炼丹术”蜕变为大模型逻辑推理的“发动机”。这也许多年后会被视为 AGI 诞生的前夜。

本项目旨在以 **代码优先 (Code-First)** 的视角，对这一波澜壮阔的技术演进做一个浅显但系统的总结。从最古老的贝尔曼方程，到 2025 年巅峰的 GRPO 与 Scaling Laws，我们试图用数学的语言，记录下人类智慧闪耀的瞬间。

As the curtain falls on 2025, the explosion of **Post-Training RL**, ignited by **DeepSeek R1**, has settled into the bedrock of the industry. Standing at the dawn of 2026, we review the metamorphosis of Reinforcement Learning (RL) from "Alchemy" into the "Engine" of LLM logic.

---

## ⏳ 演进史 (The Timeline)

```mermaid
graph TD
    T1[1957: Bellman Equation<br>MDP Foundations] --> T2[1992: REINFORCE<br>Q-Learning]
    T2 --> T3[2017: PPO<br>Transformer]
    T3 --> T4[2023: DPO<br>RLHF]
    T4 --> T5[2024: GRPO<br>DeepSeek-Math]
    T5 --> T6[2025: Reasoning Era<br>OREO / COCONUT]
    T6 --> T7[2026: AGI Dawn?]

    style T1 fill:#e1f5fe,stroke:#01579b
    style T2 fill:#e1f5fe,stroke:#01579b
    style T3 fill:#fff9c4,stroke:#fbc02d
    style T4 fill:#fff9c4,stroke:#fbc02d
    style T5 fill:#f3e5f5,stroke:#7b1fa2
    style T6 fill:#f3e5f5,stroke:#7b1fa2
    style T7 fill:#ffebee,stroke:#c62828
```

---

## 📚 目录 (Table of Contents)

### 🏛️ 第一部分：基础理论 (Part I: Foundations)
> *Everything starts from a state, an action, and a reward.*
- [**第0章: 测度论与概率空间 (Measure Theory)**](./algorithms/00_Foundations/01_Theory_Derivation.md)
- [**第1章: 贝尔曼方程与MDP (Bellman Equation)**](./algorithms/01_Bellman_Equation/01_Theory_Derivation.md)
- [**第2章: 策略梯度定理 (Policy Gradient Theorem)**](./algorithms/02_Policy_Gradient/01_Theory_Derivation.md)

### 🗡️ 第二部分：经典算法 (Part II: Classic RL)
> *The Golden Age of Control.*
- [**第3章: REINFORCE**](./algorithms/03_Classic_REINFORCE/01_Theory_Derivation.md) - *The Monte Carlo PG*
- [**第4章: TRPO**](./algorithms/04_TRPO/01_Theory_Derivation.md) - *Trust Region Policy Optimization*
- [**第5章: PPO**](./algorithms/05_PPO/01_Theory_Derivation.md) - *Proximal Policy Optimization (The King)*
- [**第6章: Actor-Critic**](./algorithms/06_Actor_Critic/01_Theory_Derivation.md) - *Variance Reduction*

### ⚖️ 第三部分：偏好优化 (Part III: Preference Optimization)
> *Aligning with Human Values.*
- [**第7章: DPO**](./algorithms/07_DPO/01_Theory_Derivation.md) - *Direct Preference Optimization*
- [**第11章: ORPO**](./algorithms/11_ORPO/01_Theory_Derivation.md) - *Odds Ratio PO*
- [**第13章: SimPO**](./algorithms/13_SimPO/01_Theory_Derivation.md) - *Reference-Free Efficient Training*
- [**第14章: IPO**](./algorithms/14_IPO/01_Theory_Derivation.md) - *Identity PO*
- [**第15章: KTO**](./algorithms/15_KTO/01_Theory_Derivation.md) - *Unpaired Data Optimization*
- [**第20章: RLHF Pipeline**](./algorithms/20_RLHF_Pipeline/01_Theory_Derivation.md) - *Industry Standard PPO*

### 👥 第四部分：组相对优化 (Part IV: Group Relative Optimization)
> *The DeepSeek & Qwen Paradigm Shift.*
- [**第8章: GRPO**](./algorithms/08_GRPO/01_Theory_Derivation.md) - *DeepSeek-Math Core*
- [**第9章: DAPO**](./algorithms/09_DAPO/01_Theory_Derivation.md) - *Decoupled Advantage*
- [**第10章: GSPO**](./algorithms/10_GSPO/01_Theory_Derivation.md) - *Group Sequence PO*
- [**第12章: RLOO**](./algorithms/12_RLOO/01_Theory_Derivation.md) - *REINFORCE Leave-One-Out*
- [**第16章: GMPO**](./algorithms/16_GMPO/01_Theory_Derivation.md) - *Geometric Mean Baseline*

### 🌌 第五部分：前沿探索 (Part V: Frontiers of 2026)
> *Beyond the Horizon.*
- [**第17章: GDPO / SteerLM**](./algorithms/17_GDPO/01_Theory_Derivation.md) - *Attribute Steering*
- [**第18章: GHPO**](./algorithms/18_GHPO/01_Theory_Derivation.md) - *Hybrid SFT-RL*
- [**第19章: JustRL**](./algorithms/19_JustRL/01_Theory_Derivation.md) - *Minimalist Recipe*
- [**第21章: RL Scaling Laws**](./algorithms/21_RL_Scaling/01_Theory_Derivation.md) - *The Art of Scaling*

### 🧠 第六部分：推理时代 (Part VI: The Reasoning Era)
> *Thinking Fast and Slow.*
- [**第22章: LitePPO**](./algorithms/22_LitePPO/01_Theory_Derivation.md) - *Efficient Advantage Norm*
- [**第23章: RLVR**](./algorithms/23_RLVR/01_Theory_Derivation.md) - *Verifiable Rewards (DeepSeek R1)*
- [**第24章: OREO**](./algorithms/24_OREO/01_Theory_Derivation.md) - *Offline Reasoning Optimization*
- [**第25章: COCONUT**](./algorithms/25_COCONUT/01_Theory_Derivation.md) - *Latent Space Reasoning*

---

## 🚀 快速开始 (Quick Start)

We recommend using **uv** for lightning-fast setup.

```bash
# 1. Install uv
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Create Virtual Env & Install
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
```

### 🔬 运行示例 (Run Examples)

Every chapter follows the **4-File Structure**: `Theory`, `Implementation`, `Theory-Practice Link`, `Notebook`.

```bash
# Run GRPO Implementation
python algorithms/08_GRPO/02_Implementation.py

# Run OREO Implementation
python algorithms/24_OREO/02_Implementation.py
```

---

<div align="center">

✨ **"Ad astra per aspera. Our journey is the sea of stars."** 🌌  
🚀 **"循此苦旅，以达星辰。我们的征途是星辰大海。"** ⭐

</div>
