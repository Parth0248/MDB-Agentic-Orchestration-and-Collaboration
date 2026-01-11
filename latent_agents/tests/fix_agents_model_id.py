"""
Fix existing agents - add model_id field
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.database import db

print("Updating all agents with model_id...")

# Get all agents
agents = db.get_all_agents()
print(f"Found {len(agents)} agents")

for agent in agents:
    name = agent['name']
    
    # Assign Fireworks model based on role
    role = agent.get('role', '')
    
    if role in ['development', 'data']:
        # More powerful model for technical work
        model_id = "accounts/fireworks/models/llama-v3p1-70b-instruct"
    else:
        # Efficient model for general tasks
        model_id = "accounts/fireworks/models/llama-v3p1-8b-instruct"
    
    # Update the agent
    db.collection.update_one(
        {"name": name},
        {"$set": {"model_id": model_id}}
    )
    print(f"✅ {name}: {model_id}")

print(f"\nDone! Updated {len(agents)} agents")
