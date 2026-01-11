"""
Verify Fireworks API calls works with 70B model.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.llm.fireworks_client import fireworks_client
from latent_agents.config import config

def test_fireworks():
    print("--- Testing Fireworks API (Llama 3.1 70B) ---")
    
    model = "accounts/fireworks/models/llama-v3p1-70b-instruct"
    print(f"Target Model: {model}")
    
    try:
        response = fireworks_client.generate(
            prompt="Reply with 'Success' if you hear me.",
            model=model
        )
        print(f"✅ Response: {response}")
    except Exception as e:
        print(f"❌ Failed: {e}")

if __name__ == "__main__":
    test_fireworks()
