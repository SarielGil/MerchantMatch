"""
Israeli Companies Entity Resolution Experiment
Main entry point for running the 3-tier benchmark on Israeli company data.
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
sys.path.append(str(Path.cwd()))

from src.matcher import MerchantMatcher
from src.agent import SupplierResolutionAgent
from src.agent_advanced import AdvancedMerchantAgent
from src.cleaner import normalize_text
from src import config

load_dotenv()

print("✅ All modules imported successfully!")

# Load data
print("\n📂 Loading Israeli companies data...")
try:
    master_df = pd.read_csv('data/israeli_master.csv')
    messy_df = pd.read_csv('data/israeli_messy.csv')
    golden_df = pd.read_csv('data/israeli_golden.csv')
except FileNotFoundError:
    print("❌ Error: Israeli data files not found. Run 'prepare_israeli_data.py' first.")
    sys.exit(1)

print(f"✅ Master database: {len(master_df)} companies")
print(f"✅ Test records: {len(messy_df)} messy variations")

# Initialize agents
print("\n🤖 Initializing agents...")
baseline_matcher = MerchantMatcher(master_df)
regular_agent = SupplierResolutionAgent(master_df)
advanced_agent = AdvancedMerchantAgent(master_df)
print("✅ All agents initialized!")

def run_experiment(agent, agent_name, messy_df, golden_df):
    print(f"\n🔬 Testing: {agent_name}...")
    results = []
    correct = 0
    total = 0
    
    # We test the first 20 records for a comprehensive but fast benchmark
    limit = 20
    
    for idx, row in messy_df.head(limit).iterrows():
        start = time.time()
        
        if agent_name == "Baseline":
            candidates = agent.find_candidates(normalize_text(row['raw_name']), top_n=1)
            duration = (time.time() - start) * 1000
            pred_id = candidates.iloc[0]['id'] if not candidates.empty else None
            decision = 'MATCH' if pred_id else 'NO_MATCH'
        elif agent_name == "Advanced Agent (Gemini)":
            result = agent.resolve({'raw_name': row['raw_name']}, verbose=True)
            duration = (time.time() - start) * 1000
            pred_id = result.get('matched_id')
            decision = result.get('decision')
        else: # Regular Agent
            result = agent.resolve({'raw_name': row['raw_name']})
            duration = (time.time() - start) * 1000
            pred_id = result.get('matched_id')
            decision = result.get('decision')

        true_id = row['true_id']
        is_correct = str(pred_id) == str(true_id) if pred_id is not None else False
        
        if is_correct: correct += 1
        total += 1
        
        results.append({'time_ms': duration, 'is_correct': is_correct})
        
        status = "✅" if is_correct else "❌"
        print(f"{status} [{total}/{limit}] {row['raw_name'][:30]} -> {decision}")
        
        if agent_name != "Baseline": time.sleep(1)

    acc = (correct / total) * 100
    avg_t = np.mean([r['time_ms'] for r in results])
    print(f"\n📊 Results for {agent_name}: Acc: {acc:.1f}% | Avg Time: {avg_t:.1f}ms")
    return {'accuracy': acc, 'avg_time': avg_t}

# Run All
baseline_res = run_experiment(baseline_matcher, "Baseline", messy_df, golden_df)
regular_res = run_experiment(regular_agent, "Regular Agent (OpenAI)", messy_df, golden_df)
advanced_res = run_experiment(advanced_agent, "Advanced Agent (Gemini)", messy_df, golden_df)

print("\n" + "="*30)
print("🏆 FINAL COMPARISON SUMMARY")
print("="*30)
print(f"Baseline:       {baseline_res['accuracy']}% accuracy")
print(f"Regular Agent:  {regular_res['accuracy']}% accuracy")
print(f"Advanced Agent: {advanced_res['accuracy']}% accuracy")
print("="*30)
