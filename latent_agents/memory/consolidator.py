"""
Consolidation Mode - LRU eviction from STM to LTM.

Like the brain's sleep consolidation where recent memories
(hippocampus) are transferred to permanent storage (cortex).
"""

from datetime import datetime, timedelta
from typing import List, Dict, Optional

from .stm import stm
from .ltm import ltm


class Consolidator:
    """
    Memory Consolidation Manager.
    
    Handles:
    - Monitoring STM capacity
    - LRU memory eviction
    - Summarization before LTM storage
    - Automatic or manual consolidation triggers
    """
    
    def __init__(
        self,
        capacity_threshold: float = 0.8,  # Trigger at 80% capacity
        max_stm_count: int = 10000,  # Max memories before forced consolidation
        batch_size: int = 100  # Memories to consolidate at once
    ):
        self.capacity_threshold = capacity_threshold
        self.max_stm_count = max_stm_count
        self.batch_size = batch_size
    
    def check_capacity(self) -> Dict:
        """
        Check current STM capacity.
        
        Returns:
            Dict with count, max, percentage, needs_consolidation
        """
        current = stm.collection.count_documents({})
        percentage = current / self.max_stm_count
        
        return {
            "current_count": current,
            "max_count": self.max_stm_count,
            "percentage": percentage,
            "needs_consolidation": percentage >= self.capacity_threshold
        }
    
    def get_lru_memories(self, count: int = None) -> List[Dict]:
        """Get least recently used memories from STM."""
        count = count or self.batch_size
        return stm.get_lru_memories(count)
    
    def consolidate(
        self,
        count: int = None,
        summarize: bool = False,
        llm_client = None  # Optional LLM for summarization
    ) -> Dict:
        """
        Consolidate LRU memories from STM to LTM.
        
        Args:
            count: Number of memories to consolidate
            summarize: Whether to summarize memories before storing
            llm_client: Optional LLM client for summarization
            
        Returns:
            Consolidation report
        """
        count = count or self.batch_size
        
        # Get LRU memories
        memories = self.get_lru_memories(count)
        
        if not memories:
            return {"status": "nothing_to_consolidate", "count": 0}
        
        consolidated_ids = []
        deleted_ids = []
        
        if summarize and llm_client:
            # Group and summarize similar memories
            consolidated = self._summarize_and_store(memories, llm_client)
            consolidated_ids = consolidated
        else:
            # Direct transfer without summarization
            for mem in memories:
                mem_id = ltm.store(
                    content=mem["content"],
                    modality=mem.get("modality", "text"),
                    metadata=mem.get("metadata", {}),
                    source="consolidated",
                    original_ids=[str(mem["_id"])]
                )
                consolidated_ids.append(mem_id)
        
        # Delete from STM
        for mem in memories:
            if stm.delete(str(mem["_id"])):
                deleted_ids.append(str(mem["_id"]))
        
        return {
            "status": "success",
            "consolidated_count": len(consolidated_ids),
            "deleted_from_stm": len(deleted_ids),
            "ltm_ids": consolidated_ids
        }
    
    def _summarize_and_store(
        self,
        memories: List[Dict],
        llm_client
    ) -> List[str]:
        """
        Summarize memories using LLM before storing in LTM.
        
        Groups similar memories and creates summaries.
        """
        # Group memories by modality
        by_modality = {}
        for m in memories:
            modality = m.get("modality", "text")
            if modality not in by_modality:
                by_modality[modality] = []
            by_modality[modality].append(m)
        
        consolidated_ids = []
        
        for modality, mems in by_modality.items():
            # Create summary prompt
            contents = "\n---\n".join([m["content"][:500] for m in mems[:10]])
            prompt = f"""Summarize the following {len(mems)} memories into a concise summary that preserves key information:

{contents}

Provide a comprehensive summary:"""
            
            try:
                summary = llm_client.generate(prompt)
                
                mem_id = ltm.store(
                    content=summary,
                    modality=modality,
                    metadata={"summarized_from": len(mems)},
                    source="consolidated",
                    original_ids=[str(m["_id"]) for m in mems]
                )
                consolidated_ids.append(mem_id)
            except Exception as e:
                print(f"⚠️ Summarization failed: {e}")
                # Fallback: store individually
                for m in mems:
                    mem_id = ltm.store(
                        content=m["content"],
                        modality=modality,
                        source="consolidated"
                    )
                    consolidated_ids.append(mem_id)
        
        return consolidated_ids
    
    def auto_consolidate_if_needed(self, llm_client=None) -> Optional[Dict]:
        """
        Check capacity and consolidate if threshold exceeded.
        
        Returns consolidation report if triggered, None otherwise.
        """
        status = self.check_capacity()
        
        if status["needs_consolidation"]:
            print(f"🌙 Consolidation triggered ({status['percentage']:.1%} capacity)")
            return self.consolidate(summarize=llm_client is not None, llm_client=llm_client)
        
        return None


# Singleton instance
consolidator = Consolidator()
