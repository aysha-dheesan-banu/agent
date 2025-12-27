"""
Embedding Engine for Lifelong Intelligence AI
==============================================

This module provides a unified interface for generating embeddings.
Supports multiple backends: sentence-transformers (local) or OpenAI API.

The embedding engine is the foundation of all memory operations,
converting text into dense vector representations for similarity search.
"""

import os
import hashlib
from typing import List, Optional, Union, Dict, Any
from abc import ABC, abstractmethod
import numpy as np
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Local embedding using sentence-transformers.
    
    Uses all-MiniLM-L6-v2 by default - a lightweight model
    that provides good quality embeddings for semantic search.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self._dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded SentenceTransformer model: {model_name}")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using local model."""
        if not texts:
            return np.array([])
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings.astype(np.float32)
    
    @property
    def dimension(self) -> int:
        return self._dimension


class OpenAIEmbedder(BaseEmbedder):
    """
    OpenAI API-based embedding.
    
    Uses text-embedding-3-small by default for cost efficiency.
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: Optional[str] = None
    ):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
            self.model_name = model_name
            # Dimensions for OpenAI models
            self._dimensions = {
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072,
                "text-embedding-ada-002": 1536
            }
            self._dimension = self._dimensions.get(model_name, 1536)
            logger.info(f"Initialized OpenAI embedder with model: {model_name}")
        except ImportError:
            raise ImportError("openai not installed. Run: pip install openai")
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API."""
        if not texts:
            return np.array([])
        
        # OpenAI has a batch limit, process in chunks
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings, dtype=np.float32)
    
    @property
    def dimension(self) -> int:
        return self._dimension


class EmbeddingCache:
    """
    LRU cache for embeddings to avoid recomputation.
    
    Uses content hashing to identify duplicate texts.
    """
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self._cache: Dict[str, np.ndarray] = {}
        self._access_order: List[str] = []
    
    def _hash_text(self, text: str) -> str:
        """Generate a hash for text content."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """Retrieve cached embedding if available."""
        key = self._hash_text(text)
        if key in self._cache:
            # Move to end (most recently used)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._cache[key]
        return None
    
    def set(self, text: str, embedding: np.ndarray) -> None:
        """Cache an embedding."""
        key = self._hash_text(text)
        
        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size:
            oldest = self._access_order.pop(0)
            del self._cache[oldest]
        
        self._cache[key] = embedding
        self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._access_order.clear()


class EmbeddingEngine:
    """
    Unified embedding engine with caching and provider abstraction.
    
    This is the main class to use for all embedding operations.
    It automatically handles caching and provider selection.
    
    Usage:
        engine = EmbeddingEngine(provider="local")
        embeddings = engine.embed(["Hello world", "How are you?"])
    """
    
    def __init__(
        self,
        provider: str = "local",
        model_name: Optional[str] = None,
        cache_size: int = 10000,
        api_key: Optional[str] = None
    ):
        """
        Initialize the embedding engine.
        
        Args:
            provider: "local" for sentence-transformers, "openai" for API
            model_name: Optional model override
            cache_size: Maximum number of cached embeddings
            api_key: Optional API key for OpenAI
        """
        self.provider = provider
        self.cache = EmbeddingCache(max_size=cache_size)
        
        if provider == "local":
            model = model_name or "all-MiniLM-L6-v2"
            self.embedder = SentenceTransformerEmbedder(model_name=model)
        elif provider == "openai":
            model = model_name or "text-embedding-3-small"
            self.embedder = OpenAIEmbedder(model_name=model, api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}")
        
        logger.info(
            f"EmbeddingEngine initialized: provider={provider}, "
            f"dimension={self.dimension}"
        )
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self.embedder.dimension
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Uses cache when available, only computes new embeddings
        for uncached texts.
        
        Args:
            texts: Single text or list of texts
            
        Returns:
            numpy array of shape (n_texts, dimension)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Check cache and find uncached texts
        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []
        
        for i, text in enumerate(texts):
            cached = self.cache.get(text)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)
        
        # Compute embeddings for uncached texts
        if uncached_texts:
            new_embeddings = self.embedder.embed(uncached_texts)
            for idx, text, embedding in zip(
                uncached_indices, uncached_texts, new_embeddings
            ):
                self.cache.set(text, embedding)
                results[idx] = embedding
        
        return np.array(results, dtype=np.float32)
    
    def embed_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Returns:
            1D numpy array of shape (dimension,)
        """
        return self.embed([text])[0]
    
    def similarity(
        self,
        query: Union[str, np.ndarray],
        candidates: Union[List[str], np.ndarray]
    ) -> np.ndarray:
        """
        Compute cosine similarity between query and candidates.
        
        Args:
            query: Query text or embedding
            candidates: List of candidate texts or embeddings matrix
            
        Returns:
            Array of similarity scores
        """
        # Get query embedding
        if isinstance(query, str):
            query_emb = self.embed_single(query)
        else:
            query_emb = query
        
        # Get candidate embeddings
        if isinstance(candidates, list):
            cand_emb = self.embed(candidates)
        else:
            cand_emb = candidates
        
        # Normalize and compute dot product (cosine similarity)
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        cand_norms = cand_emb / (
            np.linalg.norm(cand_emb, axis=1, keepdims=True) + 1e-10
        )
        
        return np.dot(cand_norms, query_norm)
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self.cache.clear()
        logger.info("Embedding cache cleared")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    
    Args:
        a: First vector
        b: Second vector
        
    Returns:
        Cosine similarity score between -1 and 1
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def batch_cosine_similarity(
    query: np.ndarray,
    candidates: np.ndarray
) -> np.ndarray:
    """
    Compute cosine similarity between query and multiple candidates.
    
    Args:
        query: Query vector of shape (d,)
        candidates: Candidate matrix of shape (n, d)
        
    Returns:
        Similarity scores of shape (n,)
    """
    query_norm = query / (np.linalg.norm(query) + 1e-10)
    cand_norms = candidates / (
        np.linalg.norm(candidates, axis=1, keepdims=True) + 1e-10
    )
    return np.dot(cand_norms, query_norm)

