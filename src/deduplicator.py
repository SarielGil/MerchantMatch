import pandas as pd
import numpy as np
from src.matcher import MerchantMatcher
from src.cleaner import normalize_text, normalize_phone

class MasterDeduplicator:
    """
    Identifies and merges duplicate records within a single database (Inner DB Cleaning).
    """
    def __init__(self, df: pd.DataFrame, similarity_threshold: float = 0.9):
        self.df = df.copy()
        self.threshold = similarity_threshold
        self.matcher = MerchantMatcher(self.df)
        
    def find_duplicate_clusters(self) -> list:
        """
        Groups records that are likely the same entity.
        Combines name similarity and phone number matching.
        """
        visited = set()
        clusters = []
        
        # Pre-normalize all phones for fast lookup
        self.df['norm_phone'] = self.df['phone'].apply(normalize_phone)
        
        for idx, row in self.df.iterrows():
            if idx in visited:
                continue
            
            # 1. Start with name similarity
            current_name = normalize_text(row['name'])
            candidates = self.matcher.find_candidates(current_name, top_n=10)
            
            # Direct indices of high similarity name matches
            match_indices = set(candidates[candidates['score'] >= self.threshold].index.tolist())
            
            # 2. Add phone matches (very strong signal)
            current_phone = row['norm_phone']
            if current_phone and len(current_phone) >= 4:
                phone_matches = self.df[self.df['norm_phone'] == current_phone].index.tolist()
                match_indices.update(phone_matches)
            
            if len(match_indices) > 1:
                cluster = match_indices
                clusters.append(cluster)
                visited.update(cluster)
            else:
                visited.add(idx)
                
        return clusters

    def merge_records(self, cluster_indices: list) -> pd.Series:
        """
        Merges a cluster of records into one canonical record.
        Heuristic: Take the longest name, the most complete phone, etc.
        """
        cluster_df = self.df.loc[list(cluster_indices)]
        
        # Heuristic for canonical name: Longest non-null name
        canonical_name = max(cluster_df['name'].dropna(), key=len) if not cluster_df['name'].dropna().empty else ""
        
        # Heuristic for phone: First non-null phone
        canonical_phone = cluster_df['phone'].dropna().iloc[0] if not cluster_df['phone'].dropna().empty else ""
        
        # Heuristic for address: longest address
        canonical_address = max(cluster_df['address'].dropna(), key=len) if not cluster_df['address'].dropna().empty else ""
        
        # Build canonical series
        canonical = cluster_df.iloc[0].copy()
        canonical['name'] = canonical_name
        canonical['phone'] = canonical_phone
        canonical['address'] = canonical_address
        
        # Keep list of original IDs for traceability
        canonical['original_ids'] = cluster_df['id'].tolist()
        
        return canonical

    def clean_database(self) -> pd.DataFrame:
        """
        Performs the full inner cleaning process.
        """
        clusters = self.find_duplicate_clusters()
        
        merged_indices = set()
        new_records = []
        
        # Handle clustered duplicates
        for cluster in clusters:
            canonical_record = self.merge_records(cluster)
            new_records.append(canonical_record)
            merged_indices.update(cluster)
            
        # Add records that weren't part of any cluster
        remaining_indices = set(self.df.index) - merged_indices
        clean_df = pd.concat([self.df.loc[list(remaining_indices)], pd.DataFrame(new_records)])
        
        # Post-processing: Ensure consistent types for columns that use string accessors later
        if not clean_df.empty:
            clean_df['phone'] = clean_df['phone'].fillna('').astype(str)
            clean_df['name'] = clean_df['name'].fillna('').astype(str)
            
        return clean_df.reset_index(drop=True)

if __name__ == "__main__":
    # Test on a small problematic set
    test_data = pd.DataFrame([
        {'id': 1, 'name': 'Hull House Association', 'address': 'Chicago', 'phone': '123-456'},
        {'id': 2, 'name': 'Hull House Assn.', 'address': 'Chicago, IL', 'phone': '123456'},
        {'id': 3, 'name': 'Google', 'address': 'Mountain View', 'phone': '999'},
        {'id': 4, 'name': 'Google Inc', 'address': 'CA', 'phone': ''}
    ])
    
    deduper = MasterDeduplicator(test_data, similarity_threshold=0.8)
    cleaned_db = deduper.clean_database()
    
    print("Original size:", len(test_data))
    print("Cleaned size:", len(cleaned_db))
    print("\nCleaned Database:")
    print(cleaned_db[['id', 'name', 'original_ids']])
