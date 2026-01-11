"""
Final System Verification - Headless
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.planner import planner
from latent_agents.executor import executor
from latent_agents.database import db

# Configuration Check
from latent_agents.config import config
print(f"Model: {config.OLLAMA_MODEL}")
print(f"Fireworks Key: {'Present' if config.FIREWORKS_API_KEY else 'Missing'}")

# 1. Run Planner with explicit "new agent" needed prompt context
print("\n--- 1. PLANNING 'Help me learn chess' ---")
task = "Help me learn chess. I need a dedicated Chess Tutor."
plan = planner.plan(task, include_memory=False)

print(f"Plan created with {len(plan['subtasks'])} subtasks.")
print(f"Activated Agents: {plan['activated_agents']}")
print(f"Needs Spawn: {any(st.get('needs_spawn') for st in plan['subtasks'])}")

# Check subtasks for matched agents
for st in plan['subtasks']:
    print(f"\nTask: {st['description'][:50]}...")
    print(f"  Required: {st.get('required_agent')}")
    print(f"  Matched: {st.get('matched_agent', {}).get('name', 'None')}")
    print(f"  Match Type: {st.get('match_type')}")
    print(f"  Needs Spawn: {st.get('needs_spawn')}")

# 2. Execute if safe
print("\n--- 2. EXECUTION ---")
if plan['subtasks']:
    try:
        # Just run the first subtask to save time/cost
        print("Executing plan...")
        result = executor.execute_plan(plan, task)
        
        print("\nExecution Results:")
        for r in result['results']:
            print(f"✅ Agent: {r['agent']}")
            print(f"   Model: {r.get('model_used', 'Unknown')}")
            print(f"   Output Len: {len(r.get('output', ''))}")
    except Exception as e:
        print(f"❌ Execution Error: {e}")
