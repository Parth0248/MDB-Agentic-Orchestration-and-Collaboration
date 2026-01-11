"""
Update all agents to use the new Maverick model.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.database import db

NEW_MODEL = "accounts/fireworks/models/llama4-maverick-instruct-basic"

print(f"Updating all agents to use model: {NEW_MODEL}...")

# Update all documents
result = db.collection.update_many(
    {},  # Match all
    {"$set": {"model_id": NEW_MODEL}}
)

print(f"✅ Matched {result.matched_count} agents")
print(f"✅ Modified {result.modified_count} agents")

# Verify
agents = db.get_all_agents()
if agents:
    print(f"Sample check ({agents[0]['name']}): {agents[0].get('model_id')}")
