"""
Agent Schema - Defines the structure of Latent Agents.
"""

from datetime import datetime
from typing import Optional, List, Any
from pydantic import BaseModel, Field
from bson import ObjectId


class Coordinates3D(BaseModel):
    """3D coordinates for agent visualization."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class AgentSchema(BaseModel):
    """
    Schema for a Latent Agent.
    
    Latent agents exist in a vectorized form until "activated" by a task.
    They contain all the information needed to instantiate a working agent.
    """
    
    # Identity
    name: str = Field(..., description="Unique name of the agent")
    role: str = Field(..., description="Primary role/function category")
    description: str = Field("", description="Human-readable description")
    
    # Behavioral Configuration
    system_prompt: str = Field(..., description="The agent's system prompt/instructions")
    tools: List[str] = Field(default_factory=list, description="List of tool names this agent can use")
    traits: List[str] = Field(default_factory=list, description="Personality/capability traits")
    
    # Vector Representation
    embedding: List[float] = Field(default_factory=list, description="Voyage AI embedding of system_prompt")
    coordinates: Coordinates3D = Field(default_factory=Coordinates3D, description="3D position for visualization")
    
    # Clustering & Organization
    cluster_id: str = Field(default="default", description="Cluster this agent belongs to")
    
    # Performance & Evolution
    performance_score: float = Field(default=0.5, description="Reward-based performance score (0-1)")
    activation_count: int = Field(default=0, description="Number of times activated")
    success_count: int = Field(default=0, description="Number of successful task completions")
    
    # Lineage
    evolved_from: Optional[str] = Field(None, description="ID of parent agent if evolved")
    version: int = Field(default=1, description="Version number for evolved agents")
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            ObjectId: str,
            datetime: lambda v: v.isoformat()
        }


def create_agent_document(
    name: str,
    role: str,
    system_prompt: str,
    tools: List[str] = None,
    traits: List[str] = None,
    description: str = "",
    cluster_id: str = "default",
    embedding: List[float] = None,
    coordinates: dict = None,
    model_id: str = "accounts/fireworks/models/llama-v3p1-70b-instruct"
) -> dict:
    """
    Create an agent document ready for MongoDB insertion.
    
    Args:
        name: Agent name
        role: Primary role category
        system_prompt: The agent's instructions
        tools: List of available tools
        traits: Personality/capability traits
        description: Human-readable description
        cluster_id: Cluster assignment
        embedding: Pre-computed embedding (optional)
        coordinates: Pre-computed 3D coordinates (optional)
        model_id: Fireworks model ID
        
    Returns:
        Dictionary ready for MongoDB insertion
    """
    return {
        "name": name,
        "role": role,
        "description": description,
        "system_prompt": system_prompt,
        "tools": tools or [],
        "traits": traits or [],
        "embedding": embedding or [],
        "coordinates": coordinates or {"x": 0.0, "y": 0.0, "z": 0.0},
        "cluster_id": cluster_id,
        "model_id": model_id,
        "performance_score": 0.5,
        "activation_count": 0,
        "success_count": 0,
        "evolved_from": None,
        "version": 1,
        "created_at": datetime.utcnow(),
        "updated_at": None
    }
