"""
Tool Registry - Dynamic registry of available tools stored in MongoDB.

Agents can query: "What tools exist for X domain?"
The planner can discover and attach tools to agents at runtime.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime

from ..database import db


class ToolRegistry:
    """
    MongoDB-backed registry for tools and MCP servers.
    """
    
    COLLECTION_NAME = "tool_registry"
    
    def __init__(self):
        self.collection = db.db[self.COLLECTION_NAME]
        self._ensure_indexes()
    
    def _ensure_indexes(self):
        """Create indexes for efficient querying."""
        try:
            self.collection.create_index("name", unique=True)
            self.collection.create_index("domains")
            self.collection.create_index("type")
        except Exception:
            pass  # Indexes may already exist
    
    def register_tool(
        self,
        name: str,
        description: str,
        domains: List[str],
        tool_type: str = "local",  # local | mcp | api
        config: Dict = None
    ) -> str:
        """
        Register a new tool in the registry.
        
        Args:
            name: Unique tool name
            description: What the tool does
            domains: List of domains this tool is relevant for (e.g., ["chess", "games"])
            tool_type: "local" (Python function), "mcp" (MCP server), "api" (external API)
            config: Configuration (e.g., MCP server URI, API key name)
            
        Returns:
            Tool ID
        """
        doc = {
            "name": name,
            "description": description,
            "domains": domains,
            "type": tool_type,
            "config": config or {},
            "usage_count": 0,
            "created_at": datetime.utcnow()
        }
        
        result = self.collection.update_one(
            {"name": name},
            {"$set": doc},
            upsert=True
        )
        
        return str(result.upserted_id or name)
    
    def find_tools_for_domain(self, domain: str) -> List[Dict]:
        """Find all tools relevant to a domain."""
        return list(self.collection.find(
            {"domains": {"$regex": domain, "$options": "i"}},
            {"_id": 0}
        ))
    
    def find_tools_by_query(self, query: str) -> List[Dict]:
        """Search tools by description or name."""
        return list(self.collection.find(
            {"$or": [
                {"name": {"$regex": query, "$options": "i"}},
                {"description": {"$regex": query, "$options": "i"}}
            ]},
            {"_id": 0}
        ))
    
    def get_tool(self, name: str) -> Optional[Dict]:
        """Get a specific tool by name."""
        return self.collection.find_one({"name": name}, {"_id": 0})
    
    def list_all(self) -> List[Dict]:
        """List all registered tools."""
        return list(self.collection.find({}, {"_id": 0}))
    
    def increment_usage(self, name: str):
        """Track tool usage for optimization."""
        self.collection.update_one(
            {"name": name},
            {"$inc": {"usage_count": 1}}
        )
    
    def seed_default_tools(self):
        """Seed the registry with built-in tools."""
        defaults = [
            {
                "name": "web_search",
                "description": "Search the internet for information using Brave Search API",
                "domains": ["general", "research", "news", "tutorials"],
                "type": "local",
                "config": {"module": "latent_agents.tools.web_search"}
            },
            {
                "name": "mongodb_query",
                "description": "Query MongoDB databases",
                "domains": ["data", "database", "analytics"],
                "type": "local",
                "config": {}
            },
            {
                "name": "code_execution",
                "description": "Execute Python code in a sandbox",
                "domains": ["development", "automation", "data"],
                "type": "local",
                "config": {}
            }
        ]
        
        for tool in defaults:
            self.register_tool(**tool)
        
        print(f"✅ Seeded {len(defaults)} default tools")


# Singleton
tool_registry = ToolRegistry()
