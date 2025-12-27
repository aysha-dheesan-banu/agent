# Utils package for Lifelong Intelligence AI
try:
    from .embeddings import EmbeddingEngine
except ImportError:
    from utils.embeddings import EmbeddingEngine

__all__ = ["EmbeddingEngine"]

