"""
Synaptic Memory System (Post-Transformer / BDH-Inspired)
=========================================================

This is the CORE innovation of the Lifelong Intelligence AI system.
Unlike traditional vector stores, Synaptic Memory stores EXPERIENCES,
not just facts.

Key Features:
- Dynamic importance scoring
- Time-based memory decay
- Hebbian-style associative learning
- Usage tracking and strengthening
- Confidence scoring with feedback updates

This implements external memory that enables continuous learning
WITHOUT modifying the underlying LLM weights.

Inspired by:
- Biological synaptic plasticity
- BDH (Beyond Dense Transformers) research
- Hopfield Networks and Modern Hopfield Networks
- Memory-Augmented Neural Networks (MANN)
"""

import os
import json
import logging
import math
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Tuple, Set
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict
import numpy as np

from utils.embeddings import EmbeddingEngine, cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class SynapticMemoryItem:
    """
    A single synaptic memory item storing an EXPERIENCE.
    
    Unlike simple documents, synaptic memories track:
    - How important they are (learned through use)
    - How often they're accessed (usage patterns)
    - When they were last relevant (recency)
    - How confident we are in them (feedback-based)
    - Associations with other memories (Hebbian learning)
    
    Attributes:
        id: Unique identifier
        content: The experience content (Q&A, interaction, insight)
        embedding: Dense vector representation
        importance_score: Dynamic importance (0.0 to 1.0)
        usage_count: Number of times retrieved
        last_accessed_time: ISO timestamp of last access
        confidence_score: Confidence based on feedback (0.0 to 1.0)
        created_at: Creation timestamp
        memory_type: Type of memory (qa, correction, insight, critical)
        metadata: Additional context
        associations: IDs of associated memories with strength
    """
    id: str
    content: str
    embedding: Optional[np.ndarray] = None
    importance_score: float = 0.5
    usage_count: int = 0
    last_accessed_time: str = field(default_factory=lambda: datetime.now().isoformat())
    confidence_score: float = 0.7
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    memory_type: str = "qa"
    metadata: Dict[str, Any] = field(default_factory=dict)
    associations: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        if self.embedding is not None:
            d['embedding'] = self.embedding.tolist()
        return d
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SynapticMemoryItem':
        """Create from dictionary."""
        if 'embedding' in data and data['embedding'] is not None:
            data['embedding'] = np.array(data['embedding'], dtype=np.float32)
        return cls(**data)
    
    def days_since_access(self) -> float:
        """Calculate days since last access."""
        last_access = datetime.fromisoformat(self.last_accessed_time)
        delta = datetime.now() - last_access
        return delta.total_seconds() / (24 * 3600)
    
    def days_since_creation(self) -> float:
        """Calculate days since creation."""
        created = datetime.fromisoformat(self.created_at)
        delta = datetime.now() - created
        return delta.total_seconds() / (24 * 3600)


class SynapticMemory:
    """
    Advanced memory system with synaptic-like plasticity.
    
    This is the key component that enables lifelong learning without
    retraining. It implements:
    
    1. IMPORTANCE SCORING
       - Increases when memory helps answer queries
       - Increases when user confirms correctness
       - Increases when marked as critical
       - Decreases when user corrects the AI
       - Decreases when conflicting information arrives
    
    2. TIME-BASED DECAY
       - Unused memories gradually fade
       - Important memories decay slower
       - Critical memories are protected from decay
    
    3. HEBBIAN ASSOCIATION
       - Memories that co-occur get linked
       - "Neurons that fire together, wire together"
       - Enables associative retrieval
    
    4. CONFIDENCE TRACKING
       - Feedback-based confidence adjustment
       - Low-confidence memories get less weight
       - High-confidence memories are trusted more
    
    Usage:
        memory = SynapticMemory(embedding_engine, persist_path="./memory.json")
        memory.add("id1", "Q: What is ML?\nA: Machine Learning is...", type="qa")
        results = memory.retrieve(query, top_k=5)
        memory.update_on_feedback("id1", feedback="correct")
    """
    
    # Memory update configuration
    DEFAULT_CONFIG = {
        # Importance adjustments
        'importance_boost_on_use': 0.05,
        'importance_boost_on_correct': 0.15,
        'importance_boost_on_critical': 0.25,
        'importance_penalty_on_incorrect': 0.20,
        'importance_penalty_on_conflict': 0.10,
        
        # Time decay parameters
        'decay_rate': 0.02,  # Daily decay rate
        'decay_floor': 0.1,  # Minimum importance after decay
        'critical_decay_protection': 0.5,  # Critical memories decay 50% slower
        
        # Confidence adjustments
        'confidence_boost_on_correct': 0.10,
        'confidence_penalty_on_incorrect': 0.15,
        
        # Hebbian learning
        'association_strength_increment': 0.1,
        'association_decay_rate': 0.01,
        'max_associations_per_memory': 50,
        
        # Retrieval parameters
        'similarity_weight': 0.5,
        'importance_weight': 0.3,
        'recency_weight': 0.1,
        'confidence_weight': 0.1
    }
    
    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        persist_path: Optional[str] = None,
        config: Optional[Dict[str, float]] = None
    ):
        """
        Initialize synaptic memory.
        
        Args:
            embedding_engine: Engine for generating embeddings
            persist_path: Path to JSON file for persistence
            config: Optional config overrides
        """
        self.embedding_engine = embedding_engine
        self.persist_path = Path(persist_path) if persist_path else None
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        
        # Memory storage
        self.memories: Dict[str, SynapticMemoryItem] = {}
        
        # Recent retrieval context for Hebbian learning
        self._recent_retrievals: List[str] = []
        self._retrieval_window_size = 10
        
        # Load existing memories
        if self.persist_path and self.persist_path.exists():
            self.load()
        
        logger.info("SynapticMemory initialized")
    
    def add(
        self,
        memory_id: str,
        content: str,
        memory_type: str = "qa",
        initial_importance: float = 0.5,
        initial_confidence: float = 0.7,
        metadata: Optional[Dict[str, Any]] = None,
        is_critical: bool = False
    ) -> SynapticMemoryItem:
        """
        Add a new synaptic memory.
        
        Args:
            memory_id: Unique identifier
            content: The experience content
            memory_type: Type (qa, correction, insight, critical)
            initial_importance: Starting importance score
            initial_confidence: Starting confidence score
            metadata: Additional context
            is_critical: Mark as critical (higher importance, slower decay)
            
        Returns:
            Created SynapticMemoryItem
        """
        # Generate embedding
        embedding = self.embedding_engine.embed_single(content)
        
        # Adjust initial importance for critical memories
        if is_critical:
            initial_importance = min(1.0, initial_importance + 0.3)
            memory_type = "critical"
        
        # Create memory item
        memory = SynapticMemoryItem(
            id=memory_id,
            content=content,
            embedding=embedding,
            importance_score=initial_importance,
            confidence_score=initial_confidence,
            memory_type=memory_type,
            metadata=metadata or {}
        )
        
        # Check if updating existing memory
        if memory_id in self.memories:
            old_memory = self.memories[memory_id]
            # Preserve usage stats but update content
            memory.usage_count = old_memory.usage_count
            memory.associations = old_memory.associations
            # Blend importance scores (give weight to history)
            memory.importance_score = (
                0.7 * initial_importance + 
                0.3 * old_memory.importance_score
            )
            logger.debug(f"Updated synaptic memory: {memory_id}")
        else:
            logger.debug(f"Added synaptic memory: {memory_id}")
        
        self.memories[memory_id] = memory
        
        # Apply Hebbian learning with recent retrievals
        self._apply_hebbian_learning(memory_id)
        
        return memory
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        type_filter: Optional[str] = None,
        min_confidence: float = 0.0,
        include_scores: bool = True
    ) -> List[Tuple[SynapticMemoryItem, Dict[str, float]]]:
        """
        Retrieve relevant synaptic memories.
        
        Uses a composite scoring function that considers:
        - Semantic similarity (embedding distance)
        - Memory importance (learned from use)
        - Recency (when last accessed)
        - Confidence (feedback-based trust)
        
        Args:
            query: Query text
            top_k: Number of memories to retrieve
            type_filter: Optional type filter
            min_confidence: Minimum confidence threshold
            include_scores: Whether to include scoring breakdown
            
        Returns:
            List of (memory, scores) tuples
        """
        if not self.memories:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_engine.embed_single(query)
        
        # Score all memories
        scored_memories = []
        
        for memory_id, memory in self.memories.items():
            # Apply type filter
            if type_filter and memory.memory_type != type_filter:
                continue
            
            # Apply confidence filter
            if memory.confidence_score < min_confidence:
                continue
            
            # Calculate component scores
            scores = self._calculate_retrieval_scores(
                query_embedding, memory
            )
            
            scored_memories.append((memory, scores))
        
        # Sort by composite score
        scored_memories.sort(
            key=lambda x: x[1]['composite'],
            reverse=True
        )
        
        # Get top-k results
        results = scored_memories[:top_k]
        
        # Update access patterns for retrieved memories
        retrieved_ids = []
        for memory, scores in results:
            self._on_memory_retrieved(memory.id)
            retrieved_ids.append(memory.id)
        
        # Update recent retrievals for Hebbian learning
        self._recent_retrievals = (
            retrieved_ids + self._recent_retrievals
        )[:self._retrieval_window_size]
        
        return results
    
    def _calculate_retrieval_scores(
        self,
        query_embedding: np.ndarray,
        memory: SynapticMemoryItem
    ) -> Dict[str, float]:
        """Calculate all scoring components for retrieval."""
        config = self.config
        
        # 1. Semantic similarity
        similarity = cosine_similarity(query_embedding, memory.embedding)
        
        # 2. Importance score (already 0-1)
        importance = memory.importance_score
        
        # 3. Recency score (exponential decay)
        days_since = memory.days_since_access()
        recency = math.exp(-0.1 * days_since)  # Half-life ~7 days
        
        # 4. Confidence score (already 0-1)
        confidence = memory.confidence_score
        
        # Compute composite score
        composite = (
            config['similarity_weight'] * similarity +
            config['importance_weight'] * importance +
            config['recency_weight'] * recency +
            config['confidence_weight'] * confidence
        )
        
        return {
            'similarity': similarity,
            'importance': importance,
            'recency': recency,
            'confidence': confidence,
            'composite': composite
        }
    
    def _on_memory_retrieved(self, memory_id: str) -> None:
        """Update memory stats on retrieval."""
        if memory_id not in self.memories:
            return
        
        memory = self.memories[memory_id]
        memory.usage_count += 1
        memory.last_accessed_time = datetime.now().isoformat()
        
        # Boost importance slightly (memory is useful)
        boost = self.config['importance_boost_on_use']
        memory.importance_score = min(
            1.0,
            memory.importance_score + boost
        )
    
    def update_on_feedback(
        self,
        memory_id: str,
        feedback: str,  # "correct", "incorrect", "critical"
        additional_context: Optional[str] = None
    ) -> Optional[SynapticMemoryItem]:
        """
        Update memory based on user feedback.
        
        This is the key mechanism for continuous learning:
        - "correct": Boost importance and confidence
        - "incorrect": Penalize importance and confidence
        - "critical": Mark as critical, boost importance significantly
        
        Args:
            memory_id: Memory to update
            feedback: Feedback type
            additional_context: Optional context for corrections
            
        Returns:
            Updated memory item or None if not found
        """
        if memory_id not in self.memories:
            logger.warning(f"Memory not found for feedback: {memory_id}")
            return None
        
        memory = self.memories[memory_id]
        config = self.config
        old_importance = memory.importance_score
        old_confidence = memory.confidence_score
        
        if feedback == "correct":
            # Positive reinforcement
            memory.importance_score = min(
                1.0,
                memory.importance_score + config['importance_boost_on_correct']
            )
            memory.confidence_score = min(
                1.0,
                memory.confidence_score + config['confidence_boost_on_correct']
            )
            logger.info(
                f"Memory {memory_id} reinforced: "
                f"importance {old_importance:.2f} -> {memory.importance_score:.2f}"
            )
            
        elif feedback == "incorrect":
            # Negative feedback - reduce trust
            memory.importance_score = max(
                0.0,
                memory.importance_score - config['importance_penalty_on_incorrect']
            )
            memory.confidence_score = max(
                0.0,
                memory.confidence_score - config['confidence_penalty_on_incorrect']
            )
            
            # Store the correction context
            if additional_context:
                memory.metadata['corrections'] = memory.metadata.get('corrections', [])
                memory.metadata['corrections'].append({
                    'context': additional_context,
                    'timestamp': datetime.now().isoformat()
                })
            
            logger.info(
                f"Memory {memory_id} corrected: "
                f"importance {old_importance:.2f} -> {memory.importance_score:.2f}"
            )
            
        elif feedback == "critical":
            # Mark as critical - high importance, slow decay
            memory.memory_type = "critical"
            memory.importance_score = min(
                1.0,
                memory.importance_score + config['importance_boost_on_critical']
            )
            memory.confidence_score = min(
                1.0,
                memory.confidence_score + 0.1
            )
            logger.info(f"Memory {memory_id} marked as CRITICAL")
        
        memory.last_accessed_time = datetime.now().isoformat()
        return memory
    
    def handle_conflict(
        self,
        memory_id: str,
        conflicting_info: str
    ) -> SynapticMemoryItem:
        """
        Handle conflicting new information.
        
        When new information conflicts with existing memory:
        1. Reduce importance of old memory
        2. Create new memory with conflict context
        
        Args:
            memory_id: Conflicting memory ID
            conflicting_info: The new conflicting information
            
        Returns:
            The newly created memory
        """
        if memory_id in self.memories:
            old_memory = self.memories[memory_id]
            old_memory.importance_score = max(
                0.0,
                old_memory.importance_score - self.config['importance_penalty_on_conflict']
            )
            old_memory.metadata['conflicted_by'] = conflicting_info
            old_memory.metadata['conflict_time'] = datetime.now().isoformat()
            logger.info(f"Memory {memory_id} marked as conflicted")
        
        # Create new memory with conflict context
        new_id = f"conflict_{memory_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        new_memory = self.add(
            memory_id=new_id,
            content=conflicting_info,
            memory_type="correction",
            initial_importance=0.6,
            initial_confidence=0.7,
            metadata={'replaces': memory_id}
        )
        
        return new_memory
    
    def _apply_hebbian_learning(self, new_memory_id: str) -> None:
        """
        Apply Hebbian-style associative learning.
        
        "Neurons that fire together, wire together."
        When memories co-occur (are retrieved together or created
        in similar contexts), strengthen their association.
        """
        config = self.config
        
        if new_memory_id not in self.memories:
            return
        
        new_memory = self.memories[new_memory_id]
        
        # Strengthen associations with recently retrieved memories
        for recent_id in self._recent_retrievals:
            if recent_id == new_memory_id:
                continue
            if recent_id not in self.memories:
                continue
            
            # Bidirectional association
            self._strengthen_association(new_memory_id, recent_id)
            self._strengthen_association(recent_id, new_memory_id)
    
    def _strengthen_association(
        self,
        memory_id_1: str,
        memory_id_2: str
    ) -> None:
        """Strengthen association between two memories."""
        if memory_id_1 not in self.memories:
            return
        
        memory = self.memories[memory_id_1]
        config = self.config
        
        # Get current association strength
        current_strength = memory.associations.get(memory_id_2, 0.0)
        
        # Strengthen with diminishing returns
        new_strength = current_strength + (
            config['association_strength_increment'] * (1 - current_strength)
        )
        
        memory.associations[memory_id_2] = min(1.0, new_strength)
        
        # Limit associations to prevent memory bloat
        if len(memory.associations) > config['max_associations_per_memory']:
            # Remove weakest associations
            sorted_assocs = sorted(
                memory.associations.items(),
                key=lambda x: x[1]
            )
            memory.associations = dict(
                sorted_assocs[-config['max_associations_per_memory']:]
            )
    
    def get_associated_memories(
        self,
        memory_id: str,
        min_strength: float = 0.3,
        top_k: int = 5
    ) -> List[Tuple[SynapticMemoryItem, float]]:
        """
        Get memories associated with a given memory.
        
        Args:
            memory_id: Source memory ID
            min_strength: Minimum association strength
            top_k: Maximum number of associations
            
        Returns:
            List of (memory, association_strength) tuples
        """
        if memory_id not in self.memories:
            return []
        
        memory = self.memories[memory_id]
        
        associations = [
            (self.memories[assoc_id], strength)
            for assoc_id, strength in memory.associations.items()
            if assoc_id in self.memories and strength >= min_strength
        ]
        
        associations.sort(key=lambda x: x[1], reverse=True)
        return associations[:top_k]
    
    def apply_time_decay(self) -> Dict[str, float]:
        """
        Apply time-based decay to all memories.
        
        Should be called periodically (e.g., daily) to implement
        forgetting of unused memories.
        
        Returns:
            Dict mapping memory_id to new importance score
        """
        config = self.config
        decay_results = {}
        
        for memory_id, memory in self.memories.items():
            days_since = memory.days_since_access()
            
            # Calculate decay
            base_decay = config['decay_rate'] * days_since
            
            # Critical memories decay slower
            if memory.memory_type == "critical":
                base_decay *= config['critical_decay_protection']
            
            # Apply decay with floor
            old_importance = memory.importance_score
            new_importance = max(
                config['decay_floor'],
                old_importance * (1 - base_decay)
            )
            
            memory.importance_score = new_importance
            decay_results[memory_id] = new_importance
            
            if old_importance != new_importance:
                logger.debug(
                    f"Decay applied to {memory_id}: "
                    f"{old_importance:.3f} -> {new_importance:.3f}"
                )
        
        # Also decay associations
        self._decay_associations()
        
        return decay_results
    
    def _decay_associations(self) -> None:
        """Apply decay to association strengths."""
        decay_rate = self.config['association_decay_rate']
        
        for memory in self.memories.values():
            decayed_associations = {}
            for assoc_id, strength in memory.associations.items():
                new_strength = strength * (1 - decay_rate)
                if new_strength >= 0.1:  # Keep only meaningful associations
                    decayed_associations[assoc_id] = new_strength
            memory.associations = decayed_associations
    
    def save(self) -> None:
        """Save synaptic memory to disk."""
        if self.persist_path is None:
            logger.warning("No persist_path set, skipping save")
            return
        
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'memories': {
                mid: mem.to_dict() 
                for mid, mem in self.memories.items()
            },
            'config': self.config,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(self.persist_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved synaptic memory: {len(self.memories)} items")
    
    def load(self) -> None:
        """Load synaptic memory from disk."""
        if self.persist_path is None or not self.persist_path.exists():
            return
        
        with open(self.persist_path, 'r') as f:
            data = json.load(f)
        
        self.memories = {
            mid: SynapticMemoryItem.from_dict(mem_data)
            for mid, mem_data in data.get('memories', {}).items()
        }
        
        # Merge saved config with current config
        saved_config = data.get('config', {})
        self.config = {**self.DEFAULT_CONFIG, **saved_config, **self.config}
        
        logger.info(f"Loaded synaptic memory: {len(self.memories)} items")
    
    def clear(self) -> None:
        """Clear all memories."""
        self.memories.clear()
        self._recent_retrievals.clear()
        logger.info("Synaptic memory cleared")
    
    def get(self, memory_id: str) -> Optional[SynapticMemoryItem]:
        """Get a specific memory by ID."""
        return self.memories.get(memory_id)
    
    def count(self) -> int:
        """Get total memory count."""
        return len(self.memories)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        if not self.memories:
            return {
                'total_memories': 0,
                'types': {},
                'avg_importance': 0,
                'avg_confidence': 0,
                'avg_usage': 0
            }
        
        types = defaultdict(int)
        importances = []
        confidences = []
        usages = []
        
        for memory in self.memories.values():
            types[memory.memory_type] += 1
            importances.append(memory.importance_score)
            confidences.append(memory.confidence_score)
            usages.append(memory.usage_count)
        
        return {
            'total_memories': len(self.memories),
            'types': dict(types),
            'avg_importance': np.mean(importances),
            'avg_confidence': np.mean(confidences),
            'avg_usage': np.mean(usages),
            'total_associations': sum(
                len(m.associations) for m in self.memories.values()
            )
        }
    
    def get_top_memories(
        self,
        n: int = 10,
        by: str = "importance"
    ) -> List[SynapticMemoryItem]:
        """
        Get top memories by a metric.
        
        Args:
            n: Number of memories to return
            by: Metric to sort by (importance, confidence, usage, recency)
            
        Returns:
            List of top memories
        """
        memories = list(self.memories.values())
        
        if by == "importance":
            memories.sort(key=lambda m: m.importance_score, reverse=True)
        elif by == "confidence":
            memories.sort(key=lambda m: m.confidence_score, reverse=True)
        elif by == "usage":
            memories.sort(key=lambda m: m.usage_count, reverse=True)
        elif by == "recency":
            memories.sort(key=lambda m: m.last_accessed_time, reverse=True)
        
        return memories[:n]
    
    def prune_low_importance(
        self,
        threshold: float = 0.15,
        min_age_days: float = 7.0
    ) -> int:
        """
        Remove memories below importance threshold.
        
        Only prunes memories older than min_age_days to give
        new memories time to prove their value.
        
        Args:
            threshold: Importance threshold for pruning
            min_age_days: Minimum age before eligible for pruning
            
        Returns:
            Number of pruned memories
        """
        to_prune = []
        
        for memory_id, memory in self.memories.items():
            if memory.memory_type == "critical":
                continue  # Never prune critical memories
            
            if memory.days_since_creation() < min_age_days:
                continue  # Too young to prune
            
            if memory.importance_score < threshold:
                to_prune.append(memory_id)
        
        for memory_id in to_prune:
            del self.memories[memory_id]
        
        if to_prune:
            logger.info(f"Pruned {len(to_prune)} low-importance memories")
        
        return len(to_prune)

