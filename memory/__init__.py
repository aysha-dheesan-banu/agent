# Memory package for Lifelong Intelligence AI
try:
    from .vector_memory import VectorMemory, MemoryDocument
    from .synaptic_memory import SynapticMemory, SynapticMemoryItem
except ImportError:
    from memory.vector_memory import VectorMemory, MemoryDocument
    from memory.synaptic_memory import SynapticMemory, SynapticMemoryItem

__all__ = [
    "VectorMemory",
    "MemoryDocument",
    "SynapticMemory",
    "SynapticMemoryItem"
]

