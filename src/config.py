"""
Centralized configuration for the Entity Resolution system.
All thresholds and hyperparameters should be defined here.
"""

# Matching thresholds
AUTO_MATCH_THRESHOLD = 0.85  # Baseline confidence above this = auto-accept
ESCALATION_THRESHOLD = 0.60  # Below this = escalate to advanced agent
DEDUP_THRESHOLD = 0.85       # Inner DB cleaning similarity threshold
PERFECT_MATCH_THRESHOLD = 1.0 # 100% match bypasses LLM agents

# TF-IDF parameters
TFIDF_NGRAM_RANGE = (2, 4)   # Character n-gram range
TFIDF_ANALYZER = 'char_wb'   # Character-level with word boundaries

# Candidate generation
TOP_N_CANDIDATES = 5         # Number of candidates to retrieve for LLM review

# Phone normalization
PHONE_COUNTRY_CODES = ['972', '1']  # Country codes to strip
PHONE_MIN_LENGTH = 4         # Minimum phone length for matching

# Model configuration
OPENAI_MODEL = "gpt-4o-mini"
GEMINI_MODEL = "gemini-2.5-flash"

# Cost estimates (USD per match)
COST_BASELINE = 0.0
COST_REGULAR_AGENT = 0.002
COST_ADVANCED_AGENT = 0.005

# File paths
DATA_DIR = "data"
MASTER_FILE = "master_suppliers.csv"
DIRTY_FILE = "dirty_leads.csv"
MESSY_FILE = "messy_merchants.csv"
GOLDEN_FILE = "golden_merchants.csv"
