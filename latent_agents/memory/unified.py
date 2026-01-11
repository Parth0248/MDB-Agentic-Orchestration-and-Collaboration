"""
Unified Memory Layer - Single interface for STM + LTM access.

Features:
- Parallel queries to both memory tiers
- Automatic routing (write to STM, read from both)
- Result merging with reranking
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict, Any

from .stm import stm, ShortTermMemory
from .ltm import ltm, LongTermMemory
from ..embeddings import embedding_service


class UnifiedMemory:
    """
    Unified Memory Access Layer.
    
    Provides a single interface for all agents to access both
    Short-Term Memory (recent, fast) and Long-Term Memory (permanent).
    """
    
    def __init__(
        self,
        stm_instance: ShortTermMemory = None,
        ltm_instance: LongTermMemory = None
    ):
        self.stm = stm_instance or stm
        self.ltm = ltm_instance or ltm
        self._executor = ThreadPoolExecutor(max_workers=4)
    
    def store(
        self,
        content: str,
        modality: str = "text",
        metadata: Optional[Dict] = None,
        permanent: bool = False
    ) -> str:
        """
        Store a memory. By default goes to STM, set permanent=True for LTM.
        
        Args:
            content: Memory content
            modality: Type (text, visual, audio)
            metadata: Additional metadata
            permanent: If True, store directly in LTM
            
        Returns:
            Memory ID
        """
        if permanent:
            return self.ltm.store(content, modality, metadata, source="original")
        else:
            return self.stm.store(content, modality, metadata)
    
    def query(
        self,
        query: str,
        top_k: int = 5,
        modality: Optional[str] = None,
        stm_only: bool = False,
        ltm_only: bool = False
    ) -> List[Dict]:
        """
        Query memories from both STM and LTM in parallel.
        
        Args:
            query: Search query
            top_k: Number of results per tier
            modality: Filter by type
            stm_only: Only search STM
            ltm_only: Only search LTM
            
        Returns:
            Merged and reranked results
        """
        results = []
        
        if stm_only:
            return self.stm.query(query, top_k, modality)
        
        if ltm_only:
            return self.ltm.query(query, top_k, modality)
        
        # Parallel query to both tiers
        try:
            stm_future = self._executor.submit(self.stm.query, query, top_k, modality)
            ltm_future = self._executor.submit(self.ltm.query, query, top_k, modality)
            
            stm_results = stm_future.result(timeout=5)
            ltm_results = ltm_future.result(timeout=5)
            
            # Tag results with source
            for r in stm_results:
                r["memory_tier"] = "stm"
            for r in ltm_results:
                r["memory_tier"] = "ltm"
            
            # Combine results
            all_results = stm_results + ltm_results
            
            # Rerank using Voyage AI
            if len(all_results) > 1:
                all_results = self._rerank(query, all_results, top_k)
            
            return all_results[:top_k]
            
        except Exception as e:
            print(f"⚠️ Unified query error: {e}")
            # Fallback to sequential
            return self.stm.query(query, top_k, modality)
    
    def _rerank(
        self,
        query: str,
        results: List[Dict],
        top_k: int
    ) -> List[Dict]:
        """Rerank results using Voyage AI reranker."""
        try:
            documents = [r["content"] for r in results]
            reranked = embedding_service.rerank(query, documents, top_k)
            
            # Reorder results based on reranking
            reordered = []
            for r in reranked:
                original = results[r["index"]]
                original["rerank_score"] = r["relevance_score"]
                reordered.append(original)
            
            return reordered
        except Exception as e:
            print(f"⚠️ Reranking failed: {e}")
            # Return original order if reranking fails
            return results
    
    def get_recent(self, count: int = 10, modality: Optional[str] = None) -> List[Dict]:
        """Get most recent memories from STM."""
        query = {}
        if modality:
            query["modality"] = modality
        
        return list(self.stm.collection.find(
            query,
            {"embedding": 0}
        ).sort("created_at", -1).limit(count))
    
    def get_stats(self) -> Dict:
        """Get combined memory statistics."""
        return {
            "stm": self.stm.get_stats(),
            "ltm": self.ltm.get_stats()
        }
    
    def setup_indexes(self):
        """Create vector search indexes for both tiers."""
        self.stm.create_vector_index()
        self.ltm.create_vector_index()
        print("✅ Memory indexes created")


# Singleton instance
memory = UnifiedMemory()
