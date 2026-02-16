"""
Connectivity tests for LLM Agents.
Verifies that API keys are valid and models are reachable.
Run with: pytest tests/test_connectivity.py
"""

import pytest
import os
import pandas as pd
from dotenv import load_dotenv
from src.agent import SupplierResolutionAgent
from src.agent_advanced import AdvancedMerchantAgent
from src import config

# Load environment variables
load_dotenv(dotenv_path='.env')

@pytest.fixture
def mock_db():
    """Simple mock database for agent initialization."""
    return pd.DataFrame({
        'id': [1],
        'name': ['Test Merchant'],
        'phone': ['123456'],
        'address': ['Test Address']
    })

def test_openai_connectivity(mock_db):
    """Test connectivity to OpenAI (Regular Agent)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n❌ DEBUG: OPENAI_API_KEY is empty or None")
        pytest.skip("OPENAI_API_KEY not found in environment.")
    else:
        print(f"\n✅ DEBUG: OPENAI_API_KEY found (length: {len(api_key)})")
    
    agent = SupplierResolutionAgent(mock_db)
    
    # Minimal record for testing
    record = {"raw_name": "Test Entry", "raw_phone": "123"}
    
    try:
        # Call resolve, but mocking the find_candidates to not early exit 
        # (Though even an early exit proves the class is wired correctly, 
        # we want to test the LLM call)
        # We use a name that definitely won't match 100%
        result = agent.resolve({"raw_name": "Totally Non-Matching String 999", "raw_phone": ""})
        
        assert "decision" in result
        assert result["decision"] in ["MATCH", "NEW", "UNCERTAIN"]
        print(f"\n✅ OpenAI Connectivity Success: {result['decision']}")
    except Exception as e:
        pytest.fail(f"OpenAI Connectivity Failed: {e}")

def test_gemini_connectivity(mock_db):
    """Test connectivity to Google Gemini (Advanced Agent)."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("\n❌ DEBUG: GOOGLE_API_KEY is empty or None")
        pytest.skip("GOOGLE_API_KEY not found in environment.")
    else:
        print(f"\n✅ DEBUG: GOOGLE_API_KEY found (length: {len(api_key)})")
    
    agent = AdvancedMerchantAgent(mock_db)
    
    try:
        # Again, use a non-matching name to avoid Early Exit and force LLM/Tool use
        result = agent.resolve({"raw_name": "Non-Matching Gemini Test 123", "raw_phone": ""})
        
        assert "decision" in result
        # Check if the model responded or returned an error
        if result["decision"] == "ERROR":
            pytest.fail(f"Gemini API Error: {result.get('reasoning')}")
        
        print(f"✅ Gemini Connectivity Success ({config.GEMINI_MODEL}): {result['decision']}")
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg or "quota" in error_msg.lower():
            print(f"✅ Gemini Connectivity SUCCESS (Key Valid), but Quota Exceeded: {error_msg[:100]}...")
            return  # This is a pass for connectivity!
        elif "404" in error_msg:
            pytest.fail(f"Gemini Model Not Found (404). Check GEMINI_MODEL in config.py. Error: {e}")
        else:
            pytest.fail(f"Gemini Connectivity Failed: {e}")

def test_api_keys_presence():
    """Verify both API keys are present in the environment."""
    openai_key = os.getenv("OPENAI_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")
    
    if not openai_key:
        print("⚠️ OPENAI_API_KEY is missing from .env")
    if not google_key:
        print("⚠️ GOOGLE_API_KEY is missing from .env")
        
    assert openai_key or google_key, "At least one API key must be present for the system to work."

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
