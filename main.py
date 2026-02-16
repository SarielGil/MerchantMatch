import argparse
import pandas as pd
import os
from dotenv import load_dotenv
from src.deduplicator import MasterDeduplicator
from src.agent_advanced import AdvancedMerchantAgent
from src.agent import SupplierResolutionAgent
from src.matcher import MerchantMatcher
from src.cleaner import normalize_text
from src.evaluator import EntityResolutionEvaluator, print_evaluation_report
from src import config

load_dotenv()


def load_datasets(use_benchmark: bool = False):
    """
    Load datasets based on mode.
    
    Args:
        use_benchmark: If True, load the 3,600-record benchmark dataset.
                      If False, load the small 3-record demo dataset.
    
    Returns:
        (master_df, dirty_df, golden_df)
    """
    if use_benchmark:
        print("📦 Loading benchmark datasets (3,600+ records)...")
        messy_df = pd.read_csv(f"{config.DATA_DIR}/{config.MESSY_FILE}")
        golden_df = pd.read_csv(f"{config.DATA_DIR}/{config.GOLDEN_FILE}")
        
        # Create master from golden (grouped by True Id)
        master_df = golden_df.groupby('True Id').first().reset_index()
        master_df = master_df.rename(columns={
            'True Id': 'id',
            'Site name': 'name',
            'Phone': 'phone',
            'Address': 'address'
        })
        master_df = master_df[['id', 'name', 'phone', 'address']]
        
        # Use messy as dirty
        dirty_df = messy_df.rename(columns={
            'Site name': 'raw_name',
            'Phone': 'raw_phone'
        })
        dirty_df = dirty_df[['raw_name', 'raw_phone']].fillna('')
        
        return master_df, dirty_df, golden_df
    else:
        print("📦 Loading demo datasets (3 records)...")
        master_df = pd.read_csv(f"{config.DATA_DIR}/{config.MASTER_FILE}")
        dirty_df = pd.read_csv(f"{config.DATA_DIR}/{config.DIRTY_FILE}")
        return master_df, dirty_df, None


def deduplicate_master(master_df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform inner DB cleaning on the master database.
    """
    print("\n🧹 Starting Inner DB Cleaning...")
    deduper = MasterDeduplicator(master_df, similarity_threshold=config.DEDUP_THRESHOLD)
    clean_master = deduper.clean_database()
    
    duplicates_found = len(master_df) - len(clean_master)
    print(f"✅ Merged {duplicates_found} near-duplicate master records")
    print(f"📊 Master DB: {len(master_df)} → {len(clean_master)} records\n")
    
    return clean_master


def run_baseline(master_df: pd.DataFrame, dirty_df: pd.DataFrame, limit: int = None):
    """
    Run the baseline TF-IDF matcher.
    """
    print("\n" + "="*80)
    print("🛠️  TIER 1: BASELINE MATCHER")
    print("="*80)
    
    matcher = MerchantMatcher(master_df)
    predictions = {}
    
    records_to_process = dirty_df.head(limit) if limit else dirty_df
    
    for idx, row in records_to_process.iterrows():
        clean_name = normalize_text(row['raw_name'])
        candidates = matcher.find_candidates(clean_name, top_n=1)
        
        if not candidates.empty:
            top = candidates.iloc[0]
            predictions[idx] = master_df.index[master_df['name'] == top['name']].tolist()[0]
            
            if len(predictions) <= 5:  # Show first 5
                print(f"✅ {row['raw_name'][:40]:40} → {top['name'][:40]:40} ({top['score']*100:.1f}%)")
    
    if len(predictions) > 5:
        print(f"... and {len(predictions) - 5} more matches")
    
    return predictions


def run_regular_agent(master_df: pd.DataFrame, dirty_df: pd.DataFrame, limit: int = None):
    """
    Run the Regular Agent (OpenAI).
    """
    print("\n" + "="*80)
    print("🤖 TIER 2: REGULAR AGENT (OpenAI GPT-4o-mini)")
    print("="*80)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not found. Skipping Regular Agent.")
        return {}
    
    agent = SupplierResolutionAgent(master_df)
    predictions = {}
    
    records_to_process = dirty_df.head(limit) if limit else dirty_df
    
    for idx, row in records_to_process.iterrows():
        record = {'raw_name': row['raw_name'], 'raw_phone': row['raw_phone']}
        result = agent.resolve(record)
        
        if result.get('decision') == 'MATCH' and result.get('matched_id'):
            # Find the master index for this ID
            matched_rows = master_df[master_df['id'] == result['matched_id']]
            if not matched_rows.empty:
                predictions[idx] = matched_rows.index[0]
        
        if len(predictions) <= 3:  # Show first 3
            print(f"🧠 {row['raw_name'][:40]:40} → {result.get('decision')} ({result.get('confidence', 0)}%)")
    
    if len(predictions) > 3:
        print(f"... and {len(predictions) - 3} more matches")
    
    return predictions


def run_advanced_agent(master_df: pd.DataFrame, dirty_df: pd.DataFrame, limit: int = None):
    """
    Run the Advanced Agent (Gemini with function calling).
    """
    print("\n" + "="*80)
    print("🎯 TIER 3: ADVANCED AGENT (Gemini 2.0 Flash)")
    print("="*80)
    
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  GOOGLE_API_KEY not found. Skipping Advanced Agent.")
        return {}
    
    agent = AdvancedMerchantAgent(master_df)
    predictions = {}
    
    records_to_process = dirty_df.head(limit) if limit else dirty_df
    
    for idx, row in records_to_process.iterrows():
        record = {'raw_name': row['raw_name'], 'raw_phone': row['raw_phone']}
        result = agent.resolve(record)
        
        if result.get('decision') == 'MATCH' and result.get('matched_id'):
            matched_rows = master_df[master_df['id'] == result['matched_id']]
            if not matched_rows.empty:
                predictions[idx] = matched_rows.index[0]
        
        if len(predictions) <= 3:
            print(f"✨ {row['raw_name'][:40]:40} → {result.get('decision')}")
    
    if len(predictions) > 3:
        print(f"... and {len(predictions) - 3} more matches")
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Merchant Entity Resolution System")
    parser.add_argument("--mode", choices=["baseline", "regular", "advanced", "all"], 
                       default="baseline", help="Which tier to run")
    parser.add_argument("--benchmark", action="store_true", 
                       help="Use the 3,600-record benchmark dataset instead of demo")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of records to process (for testing)")
    parser.add_argument("--evaluate", action="store_true",
                       help="Calculate evaluation metrics (requires benchmark mode)")
    parser.add_argument("--no-dedup", action="store_true",
                       help="Skip inner DB deduplication step")
    
    args = parser.parse_args()
    
    # Load data
    master_df, dirty_df, golden_df = load_datasets(use_benchmark=args.benchmark)
    
    print(f"📊 Loaded {len(master_df)} master records, {len(dirty_df)} dirty records")
    
    # Deduplicate master (unless disabled)
    if not args.no_dedup:
        master_df = deduplicate_master(master_df)
    
    # Run selected tier(s)
    results = {}
    
    if args.mode in ["baseline", "all"]:
        results['baseline'] = run_baseline(master_df, dirty_df, args.limit)
    
    if args.mode in ["regular", "all"]:
        results['regular'] = run_regular_agent(master_df, dirty_df, args.limit)
    
    if args.mode in ["advanced", "all"]:
        results['advanced'] = run_advanced_agent(master_df, dirty_df, args.limit)
    
    # Evaluate if requested
    if args.evaluate:
        if not args.benchmark or golden_df is None:
            print("\n⚠️  Evaluation requires --benchmark mode")
        else:
            print("\n" + "="*80)
            print("📊 EVALUATION AGAINST GROUND TRUTH")
            print("="*80)
            
            evaluator = EntityResolutionEvaluator(golden_df, id_column='True Id')
            
            for tier_name, predictions in results.items():
                if predictions:
                    metrics = evaluator.evaluate_direct(predictions)
                    print_evaluation_report(metrics, tier_name.upper())


if __name__ == "__main__":
    main()
