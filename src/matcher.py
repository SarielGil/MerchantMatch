from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz
import pandas as pd
import numpy as np
from src import config

from src.cleaner import normalize_text

class MerchantMatcher:
    def __init__(self, master_df):
        self.master_df = master_df
        self.vectorizer = TfidfVectorizer(
            analyzer=config.TFIDF_ANALYZER, 
            ngram_range=config.TFIDF_NGRAM_RANGE
        )
        # Pre-calculate vectors for master database using normalized names
        if not master_df.empty:
            clean_names = master_df['name'].apply(normalize_text).fillna('')
            self.master_vectors = self.vectorizer.fit_transform(clean_names)
        else:
            self.master_vectors = None

    def find_candidates(self, query_name, top_n=5, hybrid_scoring=True):
        if self.master_vectors is None or not query_name:
            return pd.DataFrame()
        
        # Vectorize query
        query_vec = self.vectorizer.transform([query_name])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vec, self.master_vectors).flatten()
        
        # Get top indices (more than top_n to allow for fuzzy re-ranking)
        search_n = min(top_n * 2, len(self.master_df))
        top_indices = np.argsort(similarities)[-search_n:][::-1]
        
        results = self.master_df.iloc[top_indices].copy()
        results['score'] = similarities[top_indices]
        
        if hybrid_scoring:
            # Re-calculate scores using fuzzy matching for top candidates
            hybrid_results = []
            for _, row in results.iterrows():
                # Fuzzy Ratio (0.0 to 1.0)
                f_score = self.calculate_fuzzy_score(normalize_text(row['name']), query_name) / 100.0
                # Weighted average: TF-IDF is more reliable for filtering, 
                # Fuzzy is good for re-ranking near matches.
                combined_score = (row['score'] * 0.6) + (f_score * 0.4)
                row['score'] = combined_score
                hybrid_results.append(row)
            
            results = pd.DataFrame(hybrid_results)
            results = results.sort_values(by='score', ascending=False).head(top_n)
        
        # Filter for non-zero scores
        return results[results['score'] > 0]

    def calculate_fuzzy_score(self, name1, name2):
        return fuzz.token_sort_ratio(name1, name2)
