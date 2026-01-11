"""
Cleanup script to remove generic timestamp-named agents from the database.
This ensures the system spawns NEW agents with proper descriptive names for the demo.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.database import db

def cleanup_agents():
    print("=== Cleaning up Generic Agents ===")
    
    agents = db.get_all_agents()
    deleted_count = 0
    
    for agent in agents:
        name = agent.get("name", "")
        
        # Check for pattern Agent_HHMMSS_ID
        if name.startswith("Agent_") and len(name) > 10 and any(c.isdigit() for c in name):
            print(f"  🗑️ Deleting generic agent: {name} ({agent.get('role')})")
            db.collection.delete_one({"_id": agent["_id"]})
            deleted_count += 1
            
    print(f"\n✅ Cleanup Complete. Deleted {deleted_count} generic agents.")
    print("Remaining Agents:")
    for a in db.get_all_agents():
        print(f"  - {a['name']}")

if __name__ == "__main__":
    cleanup_agents()
