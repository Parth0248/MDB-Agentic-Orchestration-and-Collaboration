"""
Script to rename existing agents to proper descriptive names.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.database import db

# Mapping from old generic names to proper descriptive names
RENAME_MAP = {
    "Agent_231150_3": "Chess Learning Specialist",
    "Agent_231316_1": "Task Analysis Expert",
    "Agent_231329_1": "Strategy Advisor",
    "Agent_231828_1": "Domain Knowledge Agent",
    "Agent_231428_1": "Research Assistant",
}

def rename_agents():
    print("=== Renaming Agents ===")
    
    agents = db.get_all_agents()
    print(f"Found {len(agents)} agents")
    
    for agent in agents:
        old_name = agent["name"]
        
        # Check if it needs renaming (starts with "Agent_")
        if old_name.startswith("Agent_"):
            new_name = RENAME_MAP.get(old_name, f"Specialist_{old_name[-3:]}")
            
            result = db.collection.update_one(
                {"name": old_name},
                {"$set": {"name": new_name, "role": "specialist"}}
            )
            
            if result.modified_count > 0:
                print(f"  Renamed: {old_name} -> {new_name}")
        else:
            print(f"  Keep: {old_name}")
    
    print("\nFinal Agent List:")
    for a in db.get_all_agents():
        print(f"  - {a['name']} ({a['role']})")

if __name__ == "__main__":
    rename_agents()
