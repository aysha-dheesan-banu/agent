"""
Vector Memory System (Long-Term Semantic Memory)
=================================================

This module implements the long-term semantic memory layer using FAISS
for efficient similarity search. It stores documents, explanations,
and Q&A pairs as dense vectors.

The vector memory serves as the "knowledge base" of the system,
providing factual grounding for the reasoning agent.
"""

import os
import json
import logging
import pickle
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

try:
    import faiss
except ImportError:
    raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

from utils.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)


@dataclass
class MemoryDocument:
    """
    A document stored in vector memory.
    
    Attributes:
        id: Unique identifier
        content: The text content
        metadata: Additional metadata (source, type, etc.)
        embedding: The dense vector representation
        created_at: Timestamp of creation
        category: Document category (document, qa, explanation, etc.)
    """
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    category: str = "document"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        if self.embedding is not None:
            d['embedding'] = self.embedding.tolist()
        return d
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryDocument':
        """Create from dictionary."""
        if 'embedding' in data and data['embedding'] is not None:
            data['embedding'] = np.array(data['embedding'], dtype=np.float32)
        return cls(**data)


class VectorMemory:
    """
    FAISS-based vector memory for semantic search.
    
    This implements the Long-Term Semantic Memory layer. It stores
    documents as dense vectors and enables fast similarity search.
    
    Features:
    - Efficient approximate nearest neighbor search
    - Persistent storage to disk
    - Category-based filtering
    - Metadata preservation
    
    Usage:
        memory = VectorMemory(embedding_engine, persist_dir="./data")
        memory.add("id1", "Paris is the capital of France", {"source": "wiki"})
        results = memory.search("What is the capital of France?", top_k=5)
    """
    
    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        persist_dir: Optional[str] = None,
        index_type: str = "flat"  # "flat" or "ivf"
    ):
        """
        Initialize the vector memory.
        
        Args:
            embedding_engine: Engine for generating embeddings
            persist_dir: Directory for persistence (None for in-memory only)
            index_type: FAISS index type - "flat" for exact, "ivf" for approximate
        """
        self.embedding_engine = embedding_engine
        self.dimension = embedding_engine.dimension
        self.persist_dir = Path(persist_dir) if persist_dir else None
        self.index_type = index_type
        
        # Document storage (id -> document)
        self.documents: Dict[str, MemoryDocument] = {}
        
        # ID mapping for FAISS (FAISS uses integer indices)
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}
        self.next_idx = 0
        
        # Initialize FAISS index
        self._init_index()
        
        # Load existing data if persist_dir exists
        if self.persist_dir and self.persist_dir.exists():
            self.load()
        
        logger.info(
            f"VectorMemory initialized: dimension={self.dimension}, "
            f"index_type={index_type}"
        )
    
    def _init_index(self) -> None:
        """Initialize the FAISS index."""
        if self.index_type == "flat":
            # Exact search using L2 distance (we normalize, so it's cosine)
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product
        elif self.index_type == "ivf":
            # Approximate search for large datasets
            quantizer = faiss.IndexFlatIP(self.dimension)
            # Number of clusters - will be set when we have enough data
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
            self.index.nprobe = 10
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
    
    def add(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        category: str = "document"
    ) -> MemoryDocument:
        """
        Add a document to memory.
        
        Args:
            doc_id: Unique document identifier
            content: The text content
            metadata: Optional metadata
            category: Document category
            
        Returns:
            The created MemoryDocument
        """
        # Generate embedding
        embedding = self.embedding_engine.embed_single(content)
        
        # Normalize for cosine similarity via inner product
        embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
        
        # Create document
        doc = MemoryDocument(
            id=doc_id,
            content=content,
            metadata=metadata or {},
            embedding=embedding,
            category=category
        )
        
        # Check if document already exists
        if doc_id in self.documents:
            # Update existing document
            old_idx = self.id_to_idx[doc_id]
            # FAISS doesn't support updates, we just add and track latest
            self.documents[doc_id] = doc
            # Add new embedding to index
            self.index.add(embedding.reshape(1, -1))
            new_idx = self.next_idx
            self.id_to_idx[doc_id] = new_idx
            self.idx_to_id[new_idx] = doc_id
            self.next_idx += 1
            logger.debug(f"Updated document: {doc_id}")
        else:
            # Add new document
            self.documents[doc_id] = doc
            self.index.add(embedding.reshape(1, -1))
            self.id_to_idx[doc_id] = self.next_idx
            self.idx_to_id[self.next_idx] = doc_id
            self.next_idx += 1
            logger.debug(f"Added document: {doc_id}")
        
        return doc
    
    def add_batch(
        self,
        documents: List[Tuple[str, str, Optional[Dict[str, Any]]]]
    ) -> List[MemoryDocument]:
        """
        Add multiple documents efficiently.
        
        Args:
            documents: List of (id, content, metadata) tuples
            
        Returns:
            List of created MemoryDocuments
        """
        if not documents:
            return []
        
        ids, contents, metadatas = [], [], []
        for doc in documents:
            ids.append(doc[0])
            contents.append(doc[1])
            metadatas.append(doc[2] if len(doc) > 2 else {})
        
        # Batch embed
        embeddings = self.embedding_engine.embed(contents)
        
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-10)
        
        created_docs = []
        for i, (doc_id, content, metadata) in enumerate(zip(ids, contents, metadatas)):
            doc = MemoryDocument(
                id=doc_id,
                content=content,
                metadata=metadata or {},
                embedding=embeddings[i],
                category="document"
            )
            self.documents[doc_id] = doc
            self.id_to_idx[doc_id] = self.next_idx + i
            self.idx_to_id[self.next_idx + i] = doc_id
            created_docs.append(doc)
        
        # Batch add to index
        self.index.add(embeddings)
        self.next_idx += len(documents)
        
        logger.info(f"Batch added {len(documents)} documents")
        return created_docs
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[str] = None,
        min_score: float = 0.0
    ) -> List[Tuple[MemoryDocument, float]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            category_filter: Optional category to filter by
            min_score: Minimum similarity score threshold
            
        Returns:
            List of (document, score) tuples, sorted by score descending
        """
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_engine.embed_single(query)
        query_embedding = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        
        # Search FAISS
        # Request more results if filtering to ensure we get enough
        search_k = top_k * 3 if category_filter else top_k
        search_k = min(search_k, self.index.ntotal)
        
        scores, indices = self.index.search(
            query_embedding.reshape(1, -1),
            search_k
        )
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            doc_id = self.idx_to_id.get(idx)
            if doc_id is None or doc_id not in self.documents:
                continue
            
            doc = self.documents[doc_id]
            
            # Apply filters
            if category_filter and doc.category != category_filter:
                continue
            if score < min_score:
                continue
            
            results.append((doc, float(score)))
            
            if len(results) >= top_k:
                break
        
        return results
    
    def search_by_embedding(
        self,
        embedding: np.ndarray,
        top_k: int = 5,
        min_score: float = 0.0
    ) -> List[Tuple[MemoryDocument, float]]:
        """
        Search using a pre-computed embedding.
        
        Args:
            embedding: Query embedding vector
            top_k: Number of results
            min_score: Minimum similarity threshold
            
        Returns:
            List of (document, score) tuples
        """
        if self.index.ntotal == 0:
            return []
        
        # Normalize embedding
        embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
        
        search_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(embedding.reshape(1, -1), search_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            
            doc_id = self.idx_to_id.get(idx)
            if doc_id is None or doc_id not in self.documents:
                continue
            
            doc = self.documents[doc_id]
            if score >= min_score:
                results.append((doc, float(score)))
        
        return results
    
    def get(self, doc_id: str) -> Optional[MemoryDocument]:
        """Get a document by ID."""
        return self.documents.get(doc_id)
    
    def delete(self, doc_id: str) -> bool:
        """
        Delete a document (marks as deleted, doesn't remove from index).
        
        Note: FAISS doesn't support deletion, so we just remove from
        the documents dict. The embedding remains in the index but
        won't be returned in searches.
        """
        if doc_id in self.documents:
            del self.documents[doc_id]
            logger.debug(f"Deleted document: {doc_id}")
            return True
        return False
    
    def count(self) -> int:
        """Get the number of documents."""
        return len(self.documents)
    
    def list_categories(self) -> List[str]:
        """List all unique categories."""
        return list(set(doc.category for doc in self.documents.values()))
    
    def save(self) -> None:
        """Save memory to disk."""
        if self.persist_dir is None:
            logger.warning("No persist_dir set, skipping save")
            return
        
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = self.persist_dir / "vector_index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Save documents and mappings
        data = {
            'documents': {
                doc_id: doc.to_dict() 
                for doc_id, doc in self.documents.items()
            },
            'id_to_idx': self.id_to_idx,
            'idx_to_id': {str(k): v for k, v in self.idx_to_id.items()},
            'next_idx': self.next_idx
        }
        
        data_path = self.persist_dir / "vector_memory.json"
        with open(data_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved vector memory to {self.persist_dir}")
    
    def load(self) -> None:
        """Load memory from disk."""
        if self.persist_dir is None:
            return
        
        index_path = self.persist_dir / "vector_index.faiss"
        data_path = self.persist_dir / "vector_memory.json"
        
        if not index_path.exists() or not data_path.exists():
            logger.info("No existing vector memory found")
            return
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load documents and mappings
        with open(data_path, 'r') as f:
            data = json.load(f)
        
        self.documents = {
            doc_id: MemoryDocument.from_dict(doc_data)
            for doc_id, doc_data in data['documents'].items()
        }
        self.id_to_idx = data['id_to_idx']
        self.idx_to_id = {int(k): v for k, v in data['idx_to_id'].items()}
        self.next_idx = data['next_idx']
        
        logger.info(
            f"Loaded vector memory: {len(self.documents)} documents"
        )
    
    def clear(self) -> None:
        """Clear all memory."""
        self.documents.clear()
        self.id_to_idx.clear()
        self.idx_to_id.clear()
        self.next_idx = 0
        self._init_index()
        logger.info("Vector memory cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        categories = {}
        for doc in self.documents.values():
            categories[doc.category] = categories.get(doc.category, 0) + 1
        
        return {
            'total_documents': len(self.documents),
            'index_size': self.index.ntotal,
            'categories': categories,
            'dimension': self.dimension
        }

