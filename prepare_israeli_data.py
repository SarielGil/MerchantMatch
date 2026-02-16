"""
Prepare Israeli companies data for entity resolution experiment.
This script:
1. Loads the raw Israeli companies CSV
2. Cleans and filters the data
3. Creates a master database
4. Creates messy test records with variations
5. Samples 100 records for testing
"""

import pandas as pd
import numpy as np
import random
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

print("📂 Loading Israeli companies data...")
df = pd.read_csv('data/isrealy_compnies.csv', encoding='utf-8')
print(f"✅ Loaded {len(df):,} companies")

# Filter to active companies only
print("\n🔍 Filtering to active companies...")
df_active = df[df['סטטוס חברה'] == 'פעילה'].copy()
print(f"✅ Found {len(df_active):,} active companies")

# Select relevant columns
df_active = df_active[['מספר חברה', 'שם חברה', 'שם עיר', 'שם רחוב', 'מספר בית']].copy()
df_active.columns = ['id', 'name', 'city', 'street', 'house_number']

# Remove companies with missing names
df_active = df_active[df_active['name'].notna()].copy()
print(f"✅ After removing missing names: {len(df_active):,} companies")

# Create address field
df_active['address'] = df_active.apply(
    lambda row: f"{row['street']} {row['house_number']}, {row['city']}" 
    if pd.notna(row['street']) and pd.notna(row['city']) 
    else (row['city'] if pd.notna(row['city']) else ''),
    axis=1
)

# Sample 500 companies for master database
print("\n📊 Creating master database...")
master_df = df_active.sample(n=min(500, len(df_active)), random_state=42)
master_df = master_df[['id', 'name', 'address']].reset_index(drop=True)
print(f"✅ Master database: {len(master_df)} companies")

# Save master database
master_df.to_csv('data/israeli_master.csv', index=False, encoding='utf-8')
print(f"💾 Saved master database to data/israeli_master.csv")

# Create messy test records from a sample of 100
print("\n🎲 Creating messy test records...")
test_sample = master_df.sample(n=100, random_state=42)

def create_messy_name(name):
    """Create variations of company names"""
    variations = []
    
    # Original
    variations.append(name)
    
    # Remove "בע~מ" or "בעמ"
    clean = name.replace('בע~מ', '').replace('בעמ', '').strip()
    variations.append(clean)
    
    # Add/remove spaces
    variations.append(name.replace(' ', ''))
    variations.append(' '.join(name.split()))
    
    # Abbreviate common words
    abbrev = name.replace('חברה', 'חב').replace('ושות', 'ו~ש')
    variations.append(abbrev)
    
    # Random character errors (typos)
    if len(name) > 5:
        chars = list(name)
        pos = random.randint(1, len(chars) - 2)
        chars[pos] = random.choice('אבגדהוזחטיכלמנסעפצקרשת')
        variations.append(''.join(chars))
    
    return random.choice(variations)

messy_records = []
for idx, row in test_sample.iterrows():
    messy_records.append({
        'true_id': row['id'],
        'true_name': row['name'],
        'raw_name': create_messy_name(row['name']),
        'raw_address': row['address']
    })

messy_df = pd.DataFrame(messy_records)
messy_df.to_csv('data/israeli_messy.csv', index=False, encoding='utf-8')
print(f"💾 Saved {len(messy_df)} messy test records to data/israeli_messy.csv")

# Create golden truth file
golden_df = messy_df[['true_id', 'true_name']].copy()
golden_df.columns = ['True Id', 'Site name']
golden_df.to_csv('data/israeli_golden.csv', index=False, encoding='utf-8')
print(f"💾 Saved golden truth to data/israeli_golden.csv")

print("\n✨ Data preparation complete!")
print(f"   - Master database: {len(master_df)} companies")
print(f"   - Test records: {len(messy_df)} messy variations")
print(f"   - Golden truth: {len(golden_df)} ground truth labels")
