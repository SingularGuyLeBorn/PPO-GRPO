"""
算法名称: JustRL (LIMA / RFT)
描述: 极简主义对齐。核心是 Rejection Sampling Fine-Tuning (RFT)。

流程:
1. Generate N responses per prompt
2. Score them (Verifier / Reward Model)
3. Filter best K responses
4. SFT on best responses
"""

import torch
import numpy as np
from typing import List, Tuple

def rejection_sampling(
    model,
    tokenizer,
    prompts: List[str],
    reward_fn,         # Function: list[str] -> list[float]
    num_samples: int = 8,
    top_k: int = 1
) -> List[Tuple[str, str]]:
    """
    执行 Rejection Sampling
    
    Returns:
        List of (prompt, best_response) pairs for SFT
    """
    sft_data = []
    
    for prompt in prompts:
        # 1. Generate N samples
        # 需要设置较高的 temperature 以获得多样性
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(
            **inputs, 
            do_sample=True, 
            num_return_sequences=num_samples,
            temperature=1.0,
            max_new_tokens=256
        )
        responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        # 去掉 Prompt 部分 (视decode实现而定)
        responses = [r.replace(prompt, "").strip() for r in responses]
        
        # 2. Score
        scores = reward_fn(responses)
        
        # 3. Filter
        # 选出分最高的 Top K
        sorted_indices = np.argsort(scores)[::-1] # Descending
        best_indices = sorted_indices[:top_k]
        
        for idx in best_indices:
            best_response = responses[idx]
            best_score = scores[idx]
            
            # 可选: 阈值过滤 (Score > Threshold)
            if best_score > 0.5: 
                sft_data.append((prompt, best_response))
                
    return sft_data

# 简单 SFT Loop
def train_sft(model, sft_data):
    """标准的 SFT 训练循环"""
    pass # Implementation omitted (Standard PyTorch / HF Trainer)
