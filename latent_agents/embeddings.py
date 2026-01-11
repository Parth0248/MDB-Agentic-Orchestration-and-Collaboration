"""
Voyage AI Embeddings Service - Generates embeddings and provides reranking.
"""

import voyageai
import numpy as np
from sklearn.decomposition import PCA
from typing import Optional

from .config import config


class EmbeddingService:
    """Voyage AI embedding service for agent vectorization."""
    
    def __init__(self):
        self.client = voyageai.Client(api_key=config.VOYAGE_API_KEY)
        self.embed_model = config.VOYAGE_EMBED_MODEL
        self.rerank_model = config.VOYAGE_RERANK_MODEL
        self._pca: Optional[PCA] = None
    
    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: The text to embed
            
        Returns:
            List of floats representing the embedding
        """
        result = self.client.embed(
            texts=[text],
            model=self.embed_model,
            input_type="document"
        )
        return result.embeddings[0]
    
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings
        """
        result = self.client.embed(
            texts=texts,
            model=self.embed_model,
            input_type="document"
        )
        return result.embeddings
    
    def embed_query(self, query: str) -> list[float]:
        """
        Generate embedding for a query (uses 'query' input type).
        
        Args:
            query: The query text
            
        Returns:
            Query embedding
        """
        result = self.client.embed(
            texts=[query],
            model=self.embed_model,
            input_type="query"
        )
        return result.embeddings[0]
    
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 3
    ) -> list[dict]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: The search query
            documents: List of document texts to rerank
            top_k: Number of top results to return
            
        Returns:
            List of dicts with 'index', 'relevance_score', 'document'
        """
        result = self.client.rerank(
            query=query,
            documents=documents,
            model=self.rerank_model,
            top_k=top_k
        )
        
        return [
            {
                "index": r.index,
                "relevance_score": r.relevance_score,
                "document": documents[r.index]
            }
            for r in result.results
        ]
    
    def derive_3d_coordinates(
        self,
        embeddings: list[list[float]],
        fit_new_pca: bool = True
    ) -> list[dict]:
        """
        Derive 3D coordinates from embeddings using PCA.
        
        This creates a 3D visualization space where similar agents
        are positioned closer together.
        
        Args:
            embeddings: List of embedding vectors
            fit_new_pca: Whether to fit a new PCA model
            
        Returns:
            List of coordinate dicts with x, y, z
        """
        if len(embeddings) < 3:
            # Not enough data for PCA, use random positions
            return [
                {
                    "x": float(np.random.randn()),
                    "y": float(np.random.randn()),
                    "z": float(np.random.randn())
                }
                for _ in embeddings
            ]
        
        embeddings_array = np.array(embeddings)
        
        if fit_new_pca or self._pca is None:
            n_components = min(3, len(embeddings))
            self._pca = PCA(n_components=n_components)
            coords_3d = self._pca.fit_transform(embeddings_array)
        else:
            coords_3d = self._pca.transform(embeddings_array)
        
        # Normalize to reasonable range for visualization
        coords_3d = (coords_3d - coords_3d.mean(axis=0)) / (coords_3d.std(axis=0) + 1e-8)
        
        # If we have fewer than 3 components, pad with zeros
        if coords_3d.shape[1] < 3:
            padding = np.zeros((coords_3d.shape[0], 3 - coords_3d.shape[1]))
            coords_3d = np.hstack([coords_3d, padding])
        
        return [
            {
                "x": float(coords_3d[i, 0]),
                "y": float(coords_3d[i, 1]),
                "z": float(coords_3d[i, 2])
            }
            for i in range(len(embeddings))
        ]
    
    def get_single_3d_coordinate(self, embedding: list[float]) -> dict:
        """
        Get 3D coordinate for a single embedding.
        Uses stored PCA if available, otherwise random.
        """
        if self._pca is not None:
            coords = self._pca.transform([embedding])[0]
            return {
                "x": float(coords[0]),
                "y": float(coords[1]) if len(coords) > 1 else 0.0,
                "z": float(coords[2]) if len(coords) > 2 else 0.0
            }
        else:
            # Random position if PCA not fitted
            return {
                "x": float(np.random.randn()),
                "y": float(np.random.randn()),
                "z": float(np.random.randn())
            }


# Singleton instance
embedding_service = EmbeddingService()


if __name__ == "__main__":
    # Test embedding generation
    test_text = "Analyze customer sentiment and emotional tone"
    embedding = embedding_service.embed_text(test_text)
    print(f"✅ Generated embedding with {len(embedding)} dimensions")
    
    # Test query embedding
    query_emb = embedding_service.embed_query("frustrated customer email")
    print(f"✅ Query embedding: {len(query_emb)} dimensions")
