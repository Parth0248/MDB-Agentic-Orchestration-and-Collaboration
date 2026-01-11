"""
Short-Term Memory (STM) - MongoDB Atlas with local RAM cache.

Features:
- Fast in-memory LRU cache for hot queries
- MongoDB Atlas collection with TTL for auto-expiration
- Voyage AI embeddings for vector search
"""

import time
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from functools import lru_cache
from collections import OrderedDict
import threading

from ..config import config
from ..database import db
from ..embeddings import embedding_service


class LRUCache:
    """Thread-safe LRU cache for ultra-fast memory access."""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
    
    def get(self, key: str) -> Optional[Dict]:
        with self.lock:
            if key in self.cache:
                # Move to end (most recently used)
                self.cache.move_to_end(key)
                return self.cache[key]
            return None
    
    def put(self, key: str, value: Dict):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                if len(self.cache) >= self.max_size:
                    # Remove oldest
                    self.cache.popitem(last=False)
            self.cache[key] = value
    
    def clear(self):
        with self.lock:
            self.cache.clear()
    
    def size(self) -> int:
        return len(self.cache)


class ShortTermMemory:
    """
    Short-Term Memory using MongoDB Atlas with local RAM cache.
    
    - RAM cache for sub-ms access to hot memories
    - MongoDB for persistence with TTL auto-cleanup
    - Vector search via Voyage AI embeddings
    """
    
    def __init__(
        self,
        collection_name: str = "stm_memories",
        ttl_hours: int = 24,  # Memories expire after 24h
        cache_size: int = 1000
    ):
        self.collection_name = collection_name
        self.ttl_hours = ttl_hours
        self.cache = LRUCache(max_size=cache_size)
        self._collection = None
        self._index_created = False
    
    @property
    def collection(self):
        """Get the STM collection."""
        if self._collection is None:
            self._collection = db.db[self.collection_name]
            self._ensure_indexes()
        return self._collection
    
    def _ensure_indexes(self):
        """Create necessary indexes including TTL."""
        if self._index_created:
            return
        
        try:
            # TTL index for auto-expiration
            self.collection.create_index(
                "created_at",
                expireAfterSeconds=self.ttl_hours * 3600
            )
            
            # Access time index for LRU queries
            self.collection.create_index("last_accessed")
            
            # Modality index for filtering
            self.collection.create_index("modality")
            
            self._index_created = True
            print(f"✅ STM indexes created (TTL: {self.ttl_hours}h)")
        except Exception as e:
            print(f"⚠️ Index creation: {e}")
    
    def store(
        self,
        content: str,
        modality: str = "text",  # text, visual, audio
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Store a memory in STM.
        
        Args:
            content: The memory content (text)
            modality: Type of memory (text, visual, audio)
            metadata: Additional metadata
            
        Returns:
            Memory ID
        """
        # Generate embedding
        embedding = embedding_service.embed_text(content)
        
        # Create memory document
        now = datetime.utcnow()
        memory_doc = {
            "content": content,
            "modality": modality,
            "embedding": embedding,
            "metadata": metadata or {},
            "created_at": now,
            "last_accessed": now,
            "access_count": 0,
            "source": "stm"
        }
        
        # Store in MongoDB
        result = self.collection.insert_one(memory_doc)
        memory_id = str(result.inserted_id)
        
        # Add to cache
        memory_doc["_id"] = memory_id
        self.cache.put(memory_id, memory_doc)
        
        return memory_id
    
    def query(
        self,
        query: str,
        top_k: int = 5,
        modality: Optional[str] = None
    ) -> List[Dict]:
        """
        Query STM using vector similarity.
        
        Args:
            query: Search query
            top_k: Number of results
            modality: Filter by type (optional)
            
        Returns:
            List of matching memories
        """
        # Generate query embedding
        query_embedding = embedding_service.embed_query(query)
        
        # Build filter
        filter_query = {}
        if modality:
            filter_query["modality"] = modality
        
        # Vector search pipeline
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "stm_vector_index",
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": top_k * 10,
                    "limit": top_k
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "content": 1,
                    "modality": 1,
                    "metadata": 1,
                    "created_at": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        if filter_query:
            pipeline[0]["$vectorSearch"]["filter"] = filter_query
        
        results = list(self.collection.aggregate(pipeline))
        
        # Update access times
        for r in results:
            self._touch(str(r["_id"]))
        
        return results
    
    def _touch(self, memory_id: str):
        """Update last_accessed time for a memory."""
        from bson import ObjectId
        try:
            self.collection.update_one(
                {"_id": ObjectId(memory_id)},
                {
                    "$set": {"last_accessed": datetime.utcnow()},
                    "$inc": {"access_count": 1}
                }
            )
        except:
            pass
    
    def get_lru_memories(self, count: int = 10) -> List[Dict]:
        """Get least recently used memories for consolidation."""
        return list(self.collection.find(
            {},
            {"embedding": 0}
        ).sort("last_accessed", 1).limit(count))
    
    def get_recent(self, limit: int = 5) -> List[Dict]:
        """Get most recently stored memories."""
        return list(self.collection.find(
            {},
            {"embedding": 0}
        ).sort("created_at", -1).limit(limit))

    def delete(self, memory_id: str) -> bool:
        """Delete a memory from STM."""
        from bson import ObjectId
        result = self.collection.delete_one({"_id": ObjectId(memory_id)})
        return result.deleted_count > 0
    
    def get_stats(self) -> Dict:
        """Get STM statistics."""
        return {
            "total_memories": self.collection.count_documents({}),
            "cache_size": self.cache.size(),
            "ttl_hours": self.ttl_hours,
            "modalities": list(self.collection.distinct("modality"))
        }
    
    def create_vector_index(self):
        """Create vector search index for STM."""
        from pymongo.operations import SearchIndexModel
        
        try:
            existing = list(self.collection.list_search_indexes())
            if any(idx.get("name") == "stm_vector_index" for idx in existing):
                print("✅ STM vector index already exists")
                return True
            
            search_index = SearchIndexModel(
                definition={
                    "fields": [
                        {
                            "type": "vector",
                            "path": "embedding",
                            "numDimensions": config.EMBEDDING_DIMENSIONS,
                            "similarity": "cosine"
                        },
                        {"type": "filter", "path": "modality"}
                    ]
                },
                name="stm_vector_index",
                type="vectorSearch"
            )
            
            self.collection.create_search_index(search_index)
            print("✅ Created STM vector index")
            return True
        except Exception as e:
            print(f"⚠️ STM vector index: {e}")
            return False


# Singleton instance
stm = ShortTermMemory()
