"""
Test script to verify agent spawning logic in isolation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.planner.meta_planner import MetaPlanner
from latent_agents.database import db

def test_spawning():
    print("--- Testing Agent Spawning Logic ---")
    
    planner = MetaPlanner()
    
    # Mock a plan with a task that needs spawning
    plan = {
        "subtasks": [
            {
                "id": 1,
                "description": "Teach advanced chess tactics like the Sicilian Defense",
                "required_agent": "Chess Grandmaster Tutor",
                "priority": "high",
                "needs_spawn": True,
                "novelty_reason": "Topic Novelty Check"
            }
        ]
    }
    
    print("Input Plan Subtask 1:", plan["subtasks"][0])
    
    # Run spawning handler
    print("\nRunning _handle_spawning...")
    updated_plan = planner._handle_spawning(plan)
    
    subtask = updated_plan["subtasks"][0]
    print("\nUpdated Subtask 1:")
    print(f"  Matched Agent: {subtask.get('matched_agent')}")
    print(f"  Match Type: {subtask.get('match_type')}")
    
    if subtask.get('matched_agent'):
        agent_name = subtask['matched_agent']['name']
        print(f"\nVerifying agent '{agent_name}' in DB...")
        
        # Check if actually in DB
        db_agent = db.find_agent_by_name(agent_name)
        if db_agent:
            print("✅ Agent successfully created in DB!")
            print(f"  Role: {db_agent.get('role')}")
            print(f"  Model: {db_agent.get('model_id')}")
            print(f"  System Prompt: {db_agent.get('system_prompt')[:50]}...")
            
            # Clean up test agent
            print("Cleaning up test agent...")
            db.collection.delete_one({"name": agent_name})
        else:
            print("❌ Agent NOT found in DB!")
    else:
        print("❌ Spawning failed - no matched_agent set.")

if __name__ == "__main__":
    test_spawning()
