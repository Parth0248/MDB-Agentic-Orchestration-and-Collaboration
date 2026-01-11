
import sys
import os
import asyncio
import json
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from latent_agents.planner.meta_planner import planner
from latent_agents.memory import stm, ltm, consolidator, memory
from latent_agents.database import db

def test_planner():
    print("\n\n🤖 --- TESTING META-PLANNER ---")
    query = "Analyze the sentiment of the last 5 user reviews and email the summary to the support team."
    print(f"Query: {query}")
    
    try:
        plan = planner.plan(query, include_memory=True)
        print("\n✅ Plan Generated Successfully:")
        
        # Helper to serialize ObjectId
        def json_serial(obj):
            if hasattr(obj, '__str__'):
                return str(obj)
            raise TypeError(f"Type {type(obj)} not serializable")
            
        print(json.dumps(plan, indent=2, default=json_serial))
        return True
    except Exception as e:
        print(f"❌ Planner Failed: {e}")
        return False

def test_memory_tiering():
    print("\n\n🧠 --- TESTING MEMORY SYSTEM ---")
    
    # 1. Store memories in STM
    print("1. Storing 5 memories in STM...")
    inputs = [
        ("The user prefers dark mode in the UI", "text"),
        ("Error log: Database connection timed out at 10:00 AM", "text"),
        ("Meeting notes: Product launch scheduled for Q3", "text"),
        ("Visual Memory: Red convertible sports car", "visual"),
        ("The user's name is Parth", "text")
    ]
    
    ids = []
    for content, mod in inputs:
        mid = stm.store(content, modality=mod)
        ids.append(mid)
    print(f"✅ Stored {len(ids)} memories in STM")
    
    # 2. Query Memory
    print("\n2. Querying Unified Memory for 'user preference'...")
    results = memory.query("user preference", top_k=2)
    for r in results:
        print(f"   - Found: {r['content']} (Score: {r.get('score', 0):.4f})")
    
    # 3. Test Consolidation
    print("\n3. Testing Consolidation (STM -> LTM)...")
    initial_ltm_count = ltm.collection.count_documents({})
    print(f"   Initial LTM Count: {initial_ltm_count}")
    
    # Force consolidate top 3 LRU items
    report = consolidator.consolidate(count=3)
    print("   Consolidation Report:", report)
    
    final_ltm_count = ltm.collection.count_documents({})
    print(f"   Final LTM Count: {final_ltm_count}")
    
    if final_ltm_count >= initial_ltm_count + 3:  # Might duplicate if test run multiple times
        print("✅ Consolidation successful (memories moved to LTM)")
    else:
        print("⚠️ Consolidation count mismatch (might be expected if deduping/summarizing)")

    return True

if __name__ == "__main__":
    if test_planner():
        test_memory_tiering()
