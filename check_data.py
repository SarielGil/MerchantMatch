import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# Mock the environment
sys.path.append(str(Path.cwd()))

from src.cleaner import normalize_text, normalize_phone
from src.deduplicator import MasterDeduplicator

# Load the data as the notebook does
try:
    golden_full = pd.read_csv('data/golden_merchants.csv')
    master_df_raw = golden_full.groupby('True Id').first().reset_index()
    master_df_raw = master_df_raw.rename(columns={'True Id': 'id', 'Site name': 'name', 'Phone': 'phone', 'Address': 'address'})
    master_df_raw = master_df_raw[['id', 'name', 'phone', 'address']].head(500)
    
    print("Deduplicating...")
    deduper = MasterDeduplicator(master_df_raw)
    master_df = deduper.clean_database()
    
    print("\nAfter Dedup - Column dtypes:")
    print(master_df.dtypes)
    
    print("\nAfter Dedup - Phone sample:")
    print(master_df['phone'].head())
    
    print("\nAfter Dedup - Inferred phone dtype:")
    print(pd.api.types.infer_dtype(master_df['phone']))

    digits = "123"
    # Test the problematic line
    try:
        res = master_df['phone'].astype(str).str.contains(digits, na=False)
        print("\nSuccess with master_df['phone'].astype(str).str")
    except Exception as e:
        print(f"\nFailed with master_df['phone'].astype(str).str: {e}")
        
except Exception as e:
    print(f"Error: {e}")
