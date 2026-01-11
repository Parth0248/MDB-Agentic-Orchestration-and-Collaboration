"""
Long-Term Memory (LTM) - MongoDB Atlas permanent storage.

Features:
- Permanent storage for consolidated memories
- Voyage AI embeddings for vector search
- Summarization support for compressed storage
"""

from datetime import datetime
from typing import Optional, List, Dict, Any

from ..config import config
from ..database import db
from ..embeddings import embedding_service


class LongTermMemory:
    """
    Long-Term Memory using MongoDB Atlas.
    
    - Permanent storage (no TTL)
    - Supports summarized/compressed memories from STM
    - Vector search via Voyage AI embeddings
    """
    
    def __init__(self, collection_name: str = "ltm_memories"):
        self.collection_name = collection_name
        self._collection = None
        self._index_created = False
    
    @property
    def collection(self):
        """Get the LTM collection."""
        if self._collection is None:
            self._collection = db.db[self.collection_name]
            self._ensure_indexes()
        return self._collection
    
    def _ensure_indexes(self):
        """Create necessary indexes."""
        if self._index_created:
            return
        
        try:
            self.collection.create_index("created_at")
            self.collection.create_index("modality")
            self.collection.create_index("source")  # "original" or "consolidated"
            self._index_created = True
            print("✅ LTM indexes created")
        except Exception as e:
            print(f"⚠️ LTM index creation: {e}")
    
    def store(
        self,
        content: str,
        modality: str = "text",
        metadata: Optional[Dict] = None,
        source: str = "original",  # "original" or "consolidated"
        original_ids: Optional[List[str]] = None  # IDs of consolidated memories
    ) -> str:
        """
        Store a memory in LTM.
        
        Args:
            content: The memory content
            modality: Type (text, visual, audio)
            metadata: Additional metadata
            source: Whether original or consolidated from STM
            original_ids: If consolidated, the original memory IDs
            
        Returns:
            Memory ID
        """
        # Generate embedding
        embedding = embedding_service.embed_text(content)
        
        # Create memory document
        memory_doc = {
            "content": content,
            "modality": modality,
            "embedding": embedding,
            "metadata": metadata or {},
            "source": source,
            "original_ids": original_ids or [],
            "created_at": datetime.utcnow()
        }
        
        result = self.collection.insert_one(memory_doc)
        return str(result.inserted_id)
    
    def batch_store(self, memories: List[Dict]) -> List[str]:
        """
        Store multiple memories at once (for consolidation).
        
        Args:
            memories: List of memory dicts with content, modality, metadata
            
        Returns:
            List of inserted IDs
        """
        # Generate embeddings in batch
        contents = [m["content"] for m in memories]
        embeddings = embedding_service.embed_texts(contents)
        
        # Create documents
        docs = []
        now = datetime.utcnow()
        for i, m in enumerate(memories):
            docs.append({
                "content": m["content"],
                "modality": m.get("modality", "text"),
                "embedding": embeddings[i],
                "metadata": m.get("metadata", {}),
                "source": m.get("source", "consolidated"),
                "original_ids": m.get("original_ids", []),
                "created_at": now
            })
        
        result = self.collection.insert_many(docs)
        return [str(id) for id in result.inserted_ids]
    
    def query(
        self,
        query: str,
        top_k: int = 5,
        modality: Optional[str] = None
    ) -> List[Dict]:
        """
        Query LTM using vector similarity.
        
        Args:
            query: Search query
            top_k: Number of results
            modality: Filter by type (optional)
            
        Returns:
            List of matching memories
        """
        query_embedding = embedding_service.embed_query(query)
        
        filter_query = {}
        if modality:
            filter_query["modality"] = modality
        
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "ltm_vector_index",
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
                    "source": 1,
                    "created_at": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        if filter_query:
            pipeline[0]["$vectorSearch"]["filter"] = filter_query
        
        return list(self.collection.aggregate(pipeline))
    
    def get_stats(self) -> Dict:
        """Get LTM statistics."""
        return {
            "total_memories": self.collection.count_documents({}),
            "consolidated": self.collection.count_documents({"source": "consolidated"}),
            "original": self.collection.count_documents({"source": "original"}),
            "modalities": list(self.collection.distinct("modality"))
        }
    
    def create_vector_index(self):
        """Create vector search index for LTM."""
        from pymongo.operations import SearchIndexModel
        
        try:
            existing = list(self.collection.list_search_indexes())
            if any(idx.get("name") == "ltm_vector_index" for idx in existing):
                print("✅ LTM vector index already exists")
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
                        {"type": "filter", "path": "modality"},
                        {"type": "filter", "path": "source"}
                    ]
                },
                name="ltm_vector_index",
                type="vectorSearch"
            )
            
            self.collection.create_search_index(search_index)
            print("✅ Created LTM vector index")
            return True
        except Exception as e:
            print(f"⚠️ LTM vector index: {e}")
            return False


# Singleton instance
ltm = LongTermMemory()
