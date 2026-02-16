from sklearn.feature_extraction.text import TfidfVectorizer
from fuzzywuzzy import fuzz

def calculate_fuzzy_score(name1, name2):
    return fuzz.token_sort_ratio(name1, name2)

def get_top_candidates(query, database_df, top_n=3):
    # TODO: Implement TF-IDF searching
    return database_df.head(top_n)
