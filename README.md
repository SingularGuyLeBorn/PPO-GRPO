# 强化学习的数学原理 - 从贝尔曼方程到 GRPO
# Mathematical Principles of Reinforcement Learning - From Bellman Equation to GRPO

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Status](https://img.shields.io/badge/status-active-green)

## 动机 (Motivation)

强化学习 (Reinforcement Learning, RL) 是通往通用人工智能 (AGI) 的关键路径之一。从经典的贝尔曼方程到大语言模型时代的 GRPO，算法的演进伴随着数学原理的深化。

本项目旨在构建一个**图文并茂、代码优先**的知识库。传统的教程往往理论与实践脱节——要么只有枯燥的公式，要么只有难以理解的代码。我们希望打破这一壁垒：
1.  **理论可视化**：用清晰的图示和通俗的语言解释数学概念（如测度论、概率空间）。
2.  **代码可运行**：每个算法都有配套的、注释详细的 Python 实现，一键跑通。
3.  **深度链接**：理论推导、代码实现、工程优化三位一体，相互印证。

## 项目介绍 (Introduction)

本项目基于《强化学习的数学原理》一书的核心脉络，扩展了缺失的数学基础（如测度论），并紧跟 LLM 时代的最新进展（如 DeepSeek 的 GRPO）。

### 核心内容
- **基础理论**：概率空间、随机变量、测度论基础、贝尔曼方程。
- **经典算法**：REINFORCE, Actor-Critic, PPO, TRPO。
- **LLM 对齐**：RLHF, DPO, GRPO, GSPO 等前沿算法。

### 结构特点
每个算法模块包含以下四个文件，构成完整的知识闭环：
1.  `01_Theory_Derivation.md`: 详尽的数学推导，配图解说。
2.  `02_Implementation.py`: 可运行的 Python 代码，详细注释。
3.  `03_Theory_Practise_Link.md`: 理论与工程实现的对应关系解释。
4.  `04_Content.ipynb`: Jupyter Notebook 版本，交互式学习。

## 使用方法 (Usage)

### 环境配置
```bash
# 克隆仓库
git clone https://github.com/yourusername/rl-from-bellman-to-grpo.git
cd rl-from-bellman-to-grpo

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# .\venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 运行代码
进入任意算法目录，运行对应的 Python 文件：
```bash
python algorithms/00_Foundations/02_Implementation.py
```

## 我们的征途是星辰大海 (Our Journey is the Sea of Stars)

> "其称文小而其指极大，举类迩而见义远。" —— 《史记·屈原贾生列传》
>
> "Logic clearly dictates that the needs of the many outweigh the needs of the few." — Spock, *Star Trek II: The Wrath of Khan*

愿我们在这片星辰大海中，探索智能的终极奥秘。

---
*Maintained with ❤️ by the AI Community.*
