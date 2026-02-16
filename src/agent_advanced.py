import json
import os
from src.matcher import MerchantMatcher
from src.cleaner import normalize_text, normalize_phone
import google.generativeai as genai

from src import config

class AdvancedMerchantAgent:
    def __init__(self, master_df):
        self.matcher = MerchantMatcher(master_df)
        self.master_df = master_df
        
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if google_api_key:
            genai.configure(api_key=google_api_key)
            self.model = genai.GenerativeModel(
                model_name=config.GEMINI_MODEL,
                system_instruction=(
                    "You are an expert Data Steward specializing in Israeli Entity Resolution. "
                    "Your goal is to decide if a 'dirty' record matches any master record in our database. "
                    "\n\nSTRATEGY:"
                    "\n1. First, search by name to find potential candidates."
                    "\n2. If results are ambiguous or empty, search by phone or address to cross-reference."
                    "\n3. Compare all attributes (Name, Address, Phone) before deciding."
                    "\n4. If you find a match, return MATCH with the 'matched_id'."
                    "\n5. If it's definitely a new entity not in the DB, return NEW."
                    "\n6. If you are truly unsure after all searches, return UNCERTAIN."
                    "\n\nOUTPUT FORMAT: You must return a valid JSON object with: "
                    "'decision' (MATCH/NEW/UNCERTAIN), 'matched_id' (string or null), and 'reasoning' (Hebrew/English string)."
                )
            )
        else:
            self.model = None

    def search_by_name(self, name: str):
        """Search the master database for a merchant by name using fuzzy matching.
        
        Args:
            name: The name of the merchant to search for
        """
        try:
            query = normalize_text(str(name))
            results = self.matcher.find_candidates(query)
            return results.to_json(orient="records")
        except Exception as e:
            print(f"Error in search_by_name: {e}")
            return json.dumps([])

    def search_by_phone(self, phone: str):
        """Search the master database for a merchant by phone number.
        
        Args:
            phone: The phone number digits
        """
        # Ensure phone is a string and normalize it
        digits = normalize_phone(str(phone))
        if not digits:
            return json.dumps([])

        # Use a robust way to filter that handles different dtypes and avoids .str accessor issues
        # that can occur on some pandas versions when the column has mixed or non-standard types.
        try:
            # First try the vectorized approach
            mask = self.master_df['phone'].astype(str).str.contains(digits, na=False)
            results = self.master_df[mask]
        except (AttributeError, TypeError):
            # Fallback to apply if .str accessor fails
            results = self.master_df[self.master_df['phone'].apply(lambda x: digits in str(x))]
            
    def search_by_address(self, address: str):
        """Search the master database for a merchant by address keywords.
        
        Args:
            address: The address string or city to search for
        """
        try:
            query = normalize_text(str(address))
            if not query:
                return json.dumps([])
            
            # Simple keyword search in address column
            mask = self.master_df['address'].astype(str).str.contains(query, case=False, na=False)
            results = self.master_df[mask].head(10)
            return results.to_json(orient="records")
        except Exception as e:
            print(f"Error in search_by_address: {e}")
            return json.dumps([])

    def resolve(self, record, verbose=True):
        if not self.model:
            return {"decision": "ERROR", "reasoning": "GOOGLE_API_KEY not found in environment."}

        # EARLY EXIT: Pre-flight check for perfect matches to save API costs
        raw_name = record.get('raw_name', '')
        if raw_name:
            candidates = self.matcher.find_candidates(normalize_text(raw_name), top_n=1)
            if not candidates.empty and candidates.iloc[0]['score'] >= config.PERFECT_MATCH_THRESHOLD:
                top = candidates.iloc[0]
                return {
                    "decision": "MATCH",
                    "matched_id": top['id'],
                    "reasoning": f"Early Exit: Exact 100% name match found ('{top['name']}'). Skipping tool-use reasoning."
                }

        tools = [self.search_by_name, self.search_by_phone, self.search_by_address]
        chat = self.model.start_chat(enable_automatic_function_calling=True)
        
        try:
            prompt = f"Resolve this record: {json.dumps(record)}"
            response = chat.send_message(prompt, tools=tools)
            
            if verbose:
                print(f"\n--- 🧠 Thinking Process for: {record.get('raw_name')} ---")
                for message in chat.history:
                    role = message.role
                    for part in message.parts:
                        if part.text:
                            print(f"[{role.upper()}]: {part.text[:200]}...")
                        elif part.function_call:
                            args = ", ".join([f"{k}={v}" for k, v in part.function_call.args.items()])
                            print(f"[TOOL CALL]: {part.function_call.name}({args})")
                        elif part.function_response:
                            print(f"[TOOL RESULT]: {part.function_response.name} returned data.")
                print("-------------------------------------------\n")

            # Attempt to find the JSON in the text response if the model didn't use a structured output
            text = response.text
            # Simple heuristic for JSON extraction if needed, but Gemini often returns clean text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()
            
            return json.loads(text)
        except Exception as e:
            # Fallback if parsing fails or RPC fails
            error_msg = str(e)
            print(f"AdvancedMerchantAgent error: {error_msg}")
            
            # Try to get response text if available
            try:
                resp_text = response.text
            except:
                resp_text = "No response text available"

            return {
                "decision": "UNCERTAIN",
                "reasoning": f"Agent encountered an error or could not parse response: {error_msg}. Response summary: {resp_text[:100]}...",
                "error": error_msg
            }

if __name__ == "__main__":
    import pandas as pd
    from dotenv import load_dotenv
    load_dotenv()
    
    df_db = pd.read_csv("data/master_suppliers.csv")
    agent = AdvancedMerchantAgent(df_db)
    record = {"raw_name": "התעשייה האווירית", "raw_phone": "039351234"}
    # print(agent.resolve(record))
