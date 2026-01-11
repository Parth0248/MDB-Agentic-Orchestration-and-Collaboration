"""
Configuration module - loads environment variables and provides settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)


class Config:
    """Application configuration loaded from environment variables."""
    
    # MongoDB
    MONGODB_URI: str = os.getenv("MONGODB_URI", "")
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "latent_agents")
    MONGODB_COLLECTION: str = "agents"
    
    # Voyage AI
    VOYAGE_API_KEY: str = os.getenv("VOYAGE_API_KEY", "")
    VOYAGE_EMBED_MODEL: str = "voyage-3"  # Latest model
    VOYAGE_RERANK_MODEL: str = "rerank-2"
    
    # Fireworks AI (Agent Execution)
    FIREWORKS_API_KEY: str = os.getenv("FIREWORKS_API_KEY", "")
    FIREWORKS_MODEL: str = "accounts/fireworks/models/llama-v3p1-70b-instruct"
    
    # Brave Search (WebSearch Tool)
    BRAVE_API_KEY: str = os.getenv("BRAVE_API_KEY", "")
    
    # NVIDIA NIM (Alternative)
    NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")
    NVIDIA_MODEL: str = "meta/llama-3.1-70b-instruct"
    
    # Ollama (Local - Task Execution)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma3:4b")  # Corrected model name
    
    # Vector Search
    VECTOR_INDEX_NAME: str = "agent_vector_index"
    EMBEDDING_DIMENSIONS: int = 1024  # voyage-3 dimensions
    
    # Agent Retrieval
    TOP_K_AGENTS: int = 5
    RERANK_TOP_K: int = 3
    
    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present."""
        required = ["MONGODB_URI", "VOYAGE_API_KEY", "FIREWORKS_API_KEY"]
        missing = [key for key in required if not getattr(cls, key)]
        if missing:
            raise ValueError(f"Missing required config: {missing}")
        return True


# Singleton instance
config = Config()
