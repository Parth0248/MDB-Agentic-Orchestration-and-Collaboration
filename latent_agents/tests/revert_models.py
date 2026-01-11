"""
Revert agent models to known working Llama 3.1 70B due to 404 on Maverick.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.database import db

# Known working model
SAFE_MODEL = "accounts/fireworks/models/llama-v3p1-70b-instruct"

print(f"Reverting all agents to safe model: {SAFE_MODEL}...")

result = db.collection.update_many(
    {}, 
    {"$set": {"model_id": SAFE_MODEL}}
)

print(f"✅ Modified {result.modified_count} agents")
