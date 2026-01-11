"""
MongoDB Database Module - Connection and Vector Search operations.
"""

import asyncio
from datetime import datetime
from typing import Any, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from pymongo.operations import SearchIndexModel
import numpy as np

from .config import config


class MongoDBClient:
    """MongoDB client with Atlas Vector Search capabilities."""
    
    def __init__(self):
        self.uri = config.MONGODB_URI
        self.db_name = config.MONGODB_DATABASE
        self.collection_name = config.MONGODB_COLLECTION
        self._sync_client: Optional[MongoClient] = None
        self._async_client: Optional[AsyncIOMotorClient] = None
        self._server_api = ServerApi('1')
    
    @property
    def sync_client(self) -> MongoClient:
        """Get synchronous MongoDB client (lazy initialization)."""
        if self._sync_client is None:
            self._sync_client = MongoClient(self.uri, server_api=self._server_api)
        return self._sync_client
    
    @property
    def async_client(self) -> AsyncIOMotorClient:
        """Get async MongoDB client (lazy initialization)."""
        if self._async_client is None:
            self._async_client = AsyncIOMotorClient(self.uri, server_api=self._server_api)
        return self._async_client
    
    @property
    def db(self):
        """Get the database."""
        return self.sync_client[self.db_name]
    
    @property
    def async_db(self):
        """Get async database."""
        return self.async_client[self.db_name]
    
    @property
    def collection(self):
        """Get the agents collection."""
        return self.db[self.collection_name]
    
    @property
    def async_collection(self):
        """Get async agents collection."""
        return self.async_db[self.collection_name]
    
    def test_connection(self) -> bool:
        """Test MongoDB connection."""
        try:
            self.sync_client.admin.command('ping')
            print("✅ MongoDB connection successful!")
            return True
        except Exception as e:
            print(f"❌ MongoDB connection failed: {e}")
            return False
    
    def create_vector_index(self) -> bool:
        """Create vector search index for agent embeddings."""
        try:
            # Check if index already exists
            existing_indexes = list(self.collection.list_search_indexes())
            index_names = [idx.get("name") for idx in existing_indexes]
            
            if config.VECTOR_INDEX_NAME in index_names:
                print(f"✅ Vector index '{config.VECTOR_INDEX_NAME}' already exists")
                return True
            
            # Create the vector search index
            search_index_model = SearchIndexModel(
                definition={
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": config.EMBEDDING_DIMENSIONS,
                            "similarity": "cosine"
                        },
                        {
                            "type": "filter",
                            "path": "cluster_id"
                        },
                        {
                            "type": "filter",
                            "path": "role"
                        }
                    ]
                },
                name=config.VECTOR_INDEX_NAME,
                type="vectorSearch"
            )
            
            self.collection.create_search_index(search_index_model)
            print(f"✅ Created vector index '{config.VECTOR_INDEX_NAME}'")
            return True
            
        except Exception as e:
            print(f"⚠️ Vector index creation: {e}")
            return False
    
    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_query: Optional[dict] = None
    ) -> list[dict]:
        """
        Perform vector search to find similar agents.
        
        Args:
            query_embedding: The query vector
            top_k: Number of results to return
            filter_query: Optional filter for pre-filtering results
            
        Returns:
            List of matching agent documents with similarity scores
        """
        pipeline = [
            {
                "$vectorSearch": {
                    "index": config.VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": top_k * 10,
                    "limit": top_k
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "name": 1,
                    "role": 1,
                    "system_prompt": 1,
                    "tools": 1,
                    "traits": 1,
                    "coordinates": 1,
                    "cluster_id": 1,
                    "performance_score": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        if filter_query:
            pipeline[0]["$vectorSearch"]["filter"] = filter_query
        
        results = list(self.collection.aggregate(pipeline))
        return results
    
    async def async_vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 5
    ) -> list[dict]:
        """Async version of vector search."""
        pipeline = [
            {
                "$vectorSearch": {
                    "index": config.VECTOR_INDEX_NAME,
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": top_k * 10,
                    "limit": top_k
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "name": 1,
                    "role": 1,
                    "system_prompt": 1,
                    "tools": 1,
                    "traits": 1,
                    "coordinates": 1,
                    "cluster_id": 1,
                    "performance_score": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        results = []
        async for doc in self.async_collection.aggregate(pipeline):
            results.append(doc)
        return results
    
    def insert_agent(self, agent: dict) -> str:
        """Insert a new agent into the collection."""
        agent["created_at"] = datetime.utcnow()
        result = self.collection.insert_one(agent)
        return str(result.inserted_id)
    
    def insert_agents(self, agents: list[dict]) -> list[str]:
        """Insert multiple agents."""
        for agent in agents:
            agent["created_at"] = datetime.utcnow()
        result = self.collection.insert_many(agents)
        return [str(id) for id in result.inserted_ids]
    
    def get_all_agents(self) -> list[dict]:
        """Get all agents for visualization."""
        return list(self.collection.find(
            {},
            {"embedding": 0}  # Exclude embedding from results
        ))
    
    def update_agent(self, agent_id: str, updates: dict) -> bool:
        """Update an agent document by ID."""
        from bson import ObjectId
        result = self.collection.update_one(
            {"_id": ObjectId(agent_id)},
            {"$set": updates}
        )
        return result.modified_count > 0
        
    def find_agent_by_name(self, name: str) -> Optional[dict]:
        """Find an agent by its unique name."""
        return self.collection.find_one({"name": name})
        
    def update_agent_by_name(self, name: str, updates: dict) -> bool:
        """Update an agent document by name."""
        result = self.collection.update_one(
            {"name": name},
            {"$set": updates}
        )
        return result.modified_count > 0
    
    def clear_collection(self) -> int:
        """Clear all agents (for re-seeding)."""
        result = self.collection.delete_many({})
        return result.deleted_count
    
    def close(self):
        """Close database connections."""
        if self._sync_client:
            self._sync_client.close()
        if self._async_client:
            self._async_client.close()


# Singleton instance
db = MongoDBClient()


if __name__ == "__main__":
    # Test connection
    db.test_connection()
    print(f"Database: {db.db_name}")
    print(f"Collection: {db.collection_name}")
