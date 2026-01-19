"""
Script to download or create placeholder PDFs for all RL papers in the project.
Usage: python tools/download_papers.py
"""

import os
import requests
import time

PROJECT_ROOT = r"d:\ALL IN AI\强化学习的数学原理-从贝尔曼方程到GRPO"

# Paper Dictionary: {Algorithm_Name: (ArXiv_ID, Target_Dir)}
PAPERS = {
    "PPO": ("1707.06347", "algorithms/05_PPO/papers"),
    "TRPO": ("1502.05477", "algorithms/04_TRPO/papers"),
    "DPO": ("2305.18290", "algorithms/07_DPO/papers"),
    "IPO": ("2310.12036", "algorithms/14_IPO/papers"),
    "KTO": ("2402.01306", "algorithms/15_KTO/papers"),
    "ORPO": ("2403.07691", "algorithms/11_ORPO/papers"),
    "SimPO": ("2405.14734", "algorithms/13_SimPO/papers"),
    "DeepSeekMath (GRPO)": ("2402.03300", "algorithms/08_GRPO/papers"), 
    "JustRL (Simple Recipe)": ("2512.16649", "algorithms/19_JustRL/papers"),
    "LIMA (Less Is More)": ("2305.11206", "algorithms/19_JustRL/papers"),
    "SteerLM (Attribute)": ("2310.10696", "algorithms/17_GDPO/papers"),
    "GDPO (Group-Decoupled)": ("2601.05242", "algorithms/17_GDPO/papers"),
    "A2C": ("1602.01783", "algorithms/06_Actor_Critic/papers"),
    "REINFORCE": ("1807.04077", "algorithms/03_Classic_REINFORCE/papers"),
    "RLOO (BackToBasics)": ("2402.14740", "algorithms/12_RLOO/papers"),
    "GSPO (Qwen)": ("2507.18071", "algorithms/10_GSPO/papers"),
    "LitePPO": ("2508.08221", "algorithms/22_LitePPO/papers"),
    "RLVR (DeepSeek R1)": ("2501.12948", "algorithms/23_RLVR/papers"),
    "OREO": ("2412.16145", "algorithms/24_OREO/papers"),
    "COCONUT": ("2412.19379", "algorithms/25_COCONUT/papers"),
}

# Creating dummy content for papers that might not be easily downloadable or don't have ArXiv ID
# GMPO is confirmed as Conceptual/Simulated in this knowledge base context
SIMULATED_PAPERS = {
    "Meta_Scaling_RL": ("The Art of Scaling Reinforcement Learning (2025).pdf", "algorithms/21_RL_Scaling/papers"),
    "GHPO_Hybrid": ("Hybrid RLHF (Conceptual).pdf", "algorithms/18_GHPO/papers"),
    "GMPO_GeoMean": ("Geometric Mean PO (Conceptual).pdf", "algorithms/16_GMPO/papers"), 
}

def download_arxiv_pdf(arxiv_id, save_path, title_hint):
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    print(f"Downloading {title_hint} ({arxiv_id}) from {url}...")
    
    try:
        # Use a proper User-Agent to avoid being blocked
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"-> Saved to {save_path}")
            return True
        else:
            print(f"-> Failed with status {response.status_code}")
            return False
    except Exception as e:
        print(f"-> Error: {e}")
        return False

def create_placeholder_pdf(filename, save_dir, content_text):
    path = os.path.join(PROJECT_ROOT, save_dir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    md_path = path.replace(".pdf", "_Info.md")
    
    with open(md_path, "w", encoding='utf-8') as f:
        f.write(f"# Paper: {filename}\n\n")
        f.write("**NOTE**: This is a simulated or conceptual paper for the purpose of this knowledge base.\n")
        f.write(f"Content Summary:\n{content_text}")
    print(f"-> Created info file for {filename}")

def main():
    print("Starting Paper Acquisition (Fix 2.0)...\n")
    
    # 1. Download Real ArXiv Papers
    for name, (arxiv_id, rel_dir) in PAPERS.items():
        save_dir = os.path.join(PROJECT_ROOT, rel_dir)
        os.makedirs(save_dir, exist_ok=True)
        filename = f"{name.split(' ')[0]}_{arxiv_id}.pdf" # Simplify filename
        save_path = os.path.join(save_dir, filename)
        
        if os.path.exists(save_path):
            print(f"Skipping {name}, already exists at {filename}.")
            continue
            
        success = download_arxiv_pdf(arxiv_id, save_path, name)
        if success:
            time.sleep(2) # Be nice to ArXiv
        else:
            print(f"!! Failed to download {name}")
            
    # 2. Create Simulated Papers
    for name, (fname, rel_dir) in SIMULATED_PAPERS.items():
        create_placeholder_pdf(fname, rel_dir, f"Simulated content for {name}")

    print("\nAll tasks completed.")

if __name__ == "__main__":
    main()
