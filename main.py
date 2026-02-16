import argparse
import pandas as pd
from src.agent import SupplierResolutionAgent

def main():
    parser = argparse.ArgumentParser(description="Supplier Entity Resolution System")
    parser.add_argument("--mode", choices=["pipeline", "agent"], default="pipeline", help="Mode to run the system in")
    args = parser.parse_args()

    print(f"Starting system in {args.mode} mode...")
    
    # Load data (placeholders for now)
    # df_master = pd.read_csv("data/master_suppliers.csv")
    # df_dirty = pd.read_csv("data/dirty_leads.csv")

    if args.mode == "agent":
        print("Agent mode selected. Requires OpenAI API key.")
        # Logic to run agent would go here
    else:
        print("Classical pipeline mode selected.")
        # Logic for classical pipeline would go here

if __name__ == "__main__":
    main()
