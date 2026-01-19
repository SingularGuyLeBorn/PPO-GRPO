# 第25章 COCONUT (Chain of Continuous Thought)

## 1. 背景 (Background)

CoT (Chain of Thought) 虽然强大，但受限于自然语言 Token 的离散性和低带宽。
人类思考时，并不总是在脑海中念叨每一个词。很多时候是直觉的、连续的思维流。

**COCONUT (2025)** 提出了一种让 LLM 在 **潜在空间 (Latent Space)** 进行推理的范式。
模型不再输出 Token `"Let's"`, `"think"`, 而是直接输出 Continuous Embedding 用于下一步的输入。

## 2. 核心原理 (Core Principles)

### 2.1 连续思维状态 (Continuous Thought State)
$$ h_{t+1} = \text{Transformer}(h_t) $$
在思考阶段，我们切断 Language Head (Unembedding Layer)，直接将 Transformer 的最后一层 Hidden State 作为下一步 Embedding 层的输入。

### 2.2 混合训练 (Curriculum Training)
一开始训练模型输出显式的 CoT，然后逐渐减少 Token 输出，转为隐式向量传递。

## 3. 优势
1.  **效率**: 省去了 Token Decoding 和 Re-embedding 的开销。
2.  **表达力**: 连续向量空间比离散词表包含更多信息 (High Bandwidth)。
3.  **规划**: 更适合进行广度优先搜索 (BFS) 等非线性推理。
