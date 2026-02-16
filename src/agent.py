import json
import os
from typing import List, Dict
import pandas as pd
from src.matcher import MerchantMatcher
from src.cleaner import normalize_text, normalize_phone
import google.generativeai as genai

from src import config

class SupplierResolutionAgent:
    def __init__(self, db_dataframe, api_key=None):
        genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
        
        system_prompt = """
        You are an expert Data Steward. Your goal is to decide if a 'Dirty Supplier Record' matches any 'Existing Supplier' in our master database.
        
        Compare the results carefully. Look for semantic matches, abbreviations, typos, or address matches.
        
        Output a JSON with: 
           - 'decision': 'MATCH', 'NEW', or 'UNCERTAIN'
           - 'matched_id': The ID of the matching record (if 'MATCH').
           - 'confidence': 0-100 score of how sure you are.
           - 'reasoning': A short explanation of your logic.
        """
        
        self.client = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction=system_prompt
        )
        self.matcher = MerchantMatcher(db_dataframe)
        self.db = db_dataframe
    
    def resolve(self, dirty_record: Dict) -> Dict:
        """
        The main Agent Loop for the regular agent.
        1. Normalizes input.
        2. Searches for candidates using TF-IDF.
        3. LLM reasoning over the candidates via Gemini.
        """
        raw_name = dirty_record.get('raw_name', '')
        raw_phone = dirty_record.get('raw_phone', '')
        
        # 1. Search for candidates
        candidates = self.matcher.find_candidates(normalize_text(raw_name), top_n=config.TOP_N_CANDIDATES)
        
        # EARLY EXIT: If we find a 100% match, don't call the LLM
        if not candidates.empty:
            top_candidate = candidates.iloc[0]
            if top_candidate['score'] >= config.PERFECT_MATCH_THRESHOLD:
                return {
                    "decision": "MATCH",
                    "matched_id": top_candidate['id'],
                    "confidence": 100,
                    "reasoning": f"Early Exit: Exact 100% name match found for '{top_candidate['name']}'."
                }
        
        # 2. Prepare the context for the LLM
        candidates_str = ""
        if not candidates.empty:
            for i, (_, row) in enumerate(candidates.iterrows(), 1):
                name = row.get('name', 'N/A')
                phone = row.get('phone', 'N/A')
                addr = row.get('address', 'N/A')
                cid = row.get('id', 'N/A')
                score = row.get('score', 0.0)
                candidates_str += f"{i}. [ID: {cid}] Name: {name}, Phone: {phone}, Address: {addr}, Similarity Score: {score:.2f}\n"
        else:
            candidates_str = "No candidates found."

        user_message = f"""
        DIRTY RECORD:
        Name: {raw_name}
        Phone: {raw_phone}
        
        CANDIDATES FROM MASTER DATABASE:
        {candidates_str}
        
        Which candidate is the best match?
        """

        # 3. Call to Gemini LLM
        response = self.client.generate_content(
            user_message,
            generation_config={"response_mime_type": "application/json"}
        )

        return json.loads(response.text)
