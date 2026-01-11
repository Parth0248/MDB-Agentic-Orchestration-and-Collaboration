"""
Verify Fireworks API calls and agent execution.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from latent_agents.llm.fireworks_client import fireworks_client
from latent_agents.config import config
from latent_agents.executor.agent_executor import executor

def test_fireworks():
    print("--- Testing Fireworks API Direct Call ---")
    print(f"API Key present: {bool(config.FIREWORKS_API_KEY)}")
    
    try:
        response = fireworks_client.generate(
            prompt="Say 'Fireworks is working' and nothing else.",
            model="accounts/fireworks/models/llama-v3p1-8b-instruct"
        )
        print(f"✅ Direct Call Response: {response}")
    except Exception as e:
        print(f"❌ Direct Call Failed: {e}")

def verify_architecture():
    print("\n--- Architecture Verification ---")
    print("Framework: Custom Agentic Framework (No LangChain/NeMo)")
    print("Core Components:")
    print("1. MetaPlanner (Ollama/Gemma) -> Decomposes tasks")
    print("2. EmbeddingService (Voyage AI) -> Semantic Search")
    print("3. Vector DB (MongoDB Atlas) -> Stores Latent Agents")
    print("4. AgentExecutor (Fireworks AI) -> Runs activated agents")
    print("   - Agents are NOT running in Docker/Containers")
    print("   - Agents are prompt-engineered personas running on LLMs")

if __name__ == "__main__":
    verify_architecture()
    test_fireworks()
