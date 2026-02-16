import json
import os
from openai import OpenAI
from typing import List, Dict

# Initial imports for when these are implemented
# from src.matcher import find_candidates_by_name, find_candidate_by_phone

class SupplierResolutionAgent:
    def __init__(self, db_dataframe, api_key=None):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.db = db_dataframe
    
    def _search_tool(self, query: str) -> str:
        """
        Simulates a search in the database using the logic we wrote before.
        Returns a JSON string of top 3 candidates.
        """
        # This is where we would connect our TF-IDF or Fuzzy Search logic
        # For now, it's a simple exact/substring match simulation
        
        results = []
        for _, row in self.db.iterrows():
            if query.lower() in row['name'].lower() or row['name'].lower() in query.lower():
                results.append(row.to_dict())
        
        return json.dumps(results[:3]) if results else "No direct matches found."

    def resolve(self, dirty_record: Dict) -> Dict:
        """
        The main Agent Loop.
        1. Analyzes the input.
        2. Decides to search.
        3. Decides if a match is found based on reasoning.
        """
        
        # System prompt for the ReAct agent
        system_prompt = """
        You are an expert Data Steward. Your goal is to decide if a 'Dirty Supplier Record' matches any 'Existing Supplier' in our master database.
        
        You have access to a database search. 
        1. Look at the dirty record.
        2. Search for candidates in the DB using the name or phone.
        3. Compare the results. Look for semantic matches (e.g., 'IAI' = 'Israel Aerospace'), typos, or address matches.
        4. Output a JSON with: 
           - 'decision': 'MATCH' or 'NEW' or 'UNCERTAIN'
           - 'matched_id': ID of the match (if found)
           - 'reasoning': A short explanation of why.
        """

        user_message = f"""
        Dirty Record: {json.dumps(dirty_record)}
        
        Step 1: I will perform a search for you based on the name '{dirty_record.get('raw_name')}'.
        Search Results: {self._search_tool(dirty_record.get('raw_name', ''))}
        
        Step 2: Based on the record and the search results, what is your conclusion?
        """

        # Call to LLM
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        return json.loads(content)

# --- Example Usage ---
if __name__ == "__main__":
    import pandas as pd
    # Sample database
    df_db = pd.DataFrame([
        {'id': 101, 'name': 'Israel Aerospace Industries', 'address': 'Lod', 'phone': '972-3-935'},
        {'id': 102, 'name': 'Google LLC', 'address': 'Tel Aviv', 'phone': '03-763'}
    ])
    
    # Initialize agent
    agent = SupplierResolutionAgent(df_db)
    
    # Test case: Hebrew name and abbreviation
    dirty_record = {'raw_name': 'התעשייה האווירית (IAI)', 'raw_phone': '03935...'}
    
    print("Agent is thinking...")
    # Note: Requires OPENAI_API_KEY environment variable to actually run
    try:
        result = agent.resolve(dirty_record)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"Error (likely missing API KEY): {e}")
