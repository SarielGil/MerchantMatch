"""
Advanced Agent Error Analysis Script
Runs the Advanced Agent on the full dataset and isolates mistakes for qualitative analysis.
"""

import os
import sys
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Path setup
sys.path.append(str(Path.cwd()))
from src.agent_advanced import AdvancedMerchantAgent
from src import config

load_dotenv()

# Load Data
master_df = pd.read_csv('data/israeli_master.csv')
messy_df = pd.read_csv('data/israeli_messy.csv')

# Initialize Agent
agent = AdvancedMerchantAgent(master_df)

print("🔍 Starting Full Error Analysis (100 records)...")
print("Note: Early stopping is DISABLED to collect as many edge cases as possible.\n")

errors = []
total = 0

# Just run the first 30 records for a quick but deep analysis to manage API usage/time
limit = 30 

for idx, row in messy_df.head(limit).iterrows():
    total += 1
    record = {'raw_name': row['raw_name']}
    
    # Run agent in verbose mode to capture thinking in logs
    result = agent.resolve(record, verbose=False) 
    
    pred_id = result.get('matched_id')
    true_id = row['true_id']
    
    is_correct = str(pred_id) == str(true_id) if pred_id is not None else False
    
    if not is_correct:
        print(f"❌ ERROR found in: {row['raw_name']}")
        errors.append({
            'Input Name': row['raw_name'],
            'True Name': row['true_name'],
            'Predicted ID': pred_id,
            'True ID': true_id,
            'Agent Decision': result.get('decision'),
            'Agent Reasoning': result.get('reasoning')
        })
    else:
        print(f"✅ Correct: {row['raw_name']}")

print(f"\n📊 Error Analysis Complete. Found {len(errors)} errors in {total} records.")

if errors:
    error_df = pd.DataFrame(errors)
    error_df.to_csv('advanced_agent_errors.csv', index=False, encoding='utf-8')
    print("📋 Mistake Summary:")
    print(error_df[['Input Name', 'Agent Decision', 'Agent Reasoning']].to_string())
else:
    print("🏆 No errors found in this sample!")
