"""
Debug Test Script - Trace execution flow
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.planner import planner
from latent_agents.executor import executor
from latent_agents.database import db

print("=" * 80)
print("DEBUGGING AGENT EXECUTION FLOW")
print("=" * 80)

# Test 1: Check Fireworks Config
print("\n--- Test 1: Fireworks Config ---")
from latent_agents.config import config
print(f"FIREWORKS_API_KEY exists: {bool(config.FIREWORKS_API_KEY)}")
print(f"FIREWORKS_API_KEY length: {len(config.FIREWORKS_API_KEY) if config.FIREWORKS_API_KEY else 0}")

# Test 2: Generate a plan
print("\n--- Test 2: Generate Plan ---")
task = "Help me master chess tactics"
plan = planner.plan(task, include_memory=False)

print(f"\nActivated Agents: {plan['activated_agents']}")
print(f"Subtask Count: {len(plan['subtasks'])}")

for i, st in enumerate(plan['subtasks'][:3]):  # First 3 only
    print(f"\nSubtask {i+1}:")
    print(f"  Description: {st['description'][:60]}...")
    print(f"  Match Type: {st.get('match_type')}")
    print(f"  Match Score: {st.get('match_score', 'N/A')}")
    print(f"  Needs Spawn: {st.get('needs_spawn', False)}")
    if st.get('matched_agent'):
        agent = st['matched_agent']
        print(f"  Agent: {agent['name']}")
        print(f"  Model: {agent.get('model_id', 'NOT SET')}")

# Test 3: Execute the plan
print("\n--- Test 3: Execute Plan ---")
try:
    result = executor.execute_plan(plan, task)
    print(f"Execution completed!")
    print(f"Total subtasks: {result['total_subtasks']}")
    
    for r in result['results'][:2]:  # First 2
        print(f"\nAgent: {r['agent']}")
        print(f"Success: {r['success']}")
        print(f"Output preview: {r['output'][:100]}...")
        
except Exception as e:
    print(f"❌ EXECUTION FAILED: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("DEBUG TEST COMPLETE")
print("=" * 80)
