"""
Reasoning Agent - Core Orchestrator
=====================================

This is the central intelligence that orchestrates:
1. Query processing
2. Memory retrieval (both vector and synaptic)
3. Context merging and ranking
4. LLM-based response generation
5. Memory updates based on interactions
6. Explainability

The agent implements the complete agentic reasoning flow:
Query → Embed → Retrieve → Merge → Generate → Feedback → Update → Persist

This design enables the system to "learn" continuously by:
- Storing interactions as experiences
- Strengthening useful memories
- Weakening incorrect ones
- Building associative links between related concepts
"""

import os
import json
import logging
import hashlib
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np

from utils.embeddings import EmbeddingEngine
from utils.web_search import WebSearchEngine, SearchResult
from memory.vector_memory import VectorMemory, MemoryDocument
from memory.synaptic_memory import SynapticMemory, SynapticMemoryItem
from llm.base_model import BaseLLM, LLMResponse, create_llm

logger = logging.getLogger(__name__)


@dataclass
class MemoryInfluence:
    """
    Tracks how a specific memory influenced the response.
    
    Used for explainability - showing users which memories
    contributed to an answer and why.
    """
    memory_id: str
    content_preview: str
    memory_type: str  # "vector" or "synaptic"
    similarity_score: float
    importance_score: Optional[float] = None
    confidence_score: Optional[float] = None
    contribution_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentResponse:
    """
    Complete response from the reasoning agent.
    
    Includes the answer, memory influences, and metadata
    for full transparency and explainability.
    """
    query: str
    answer: str
    memory_influences: List[MemoryInfluence]
    memory_enabled: bool
    response_metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    interaction_id: str = ""
    
    def __post_init__(self):
        if not self.interaction_id:
            self.interaction_id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate unique interaction ID."""
        import uuid
        content = f"{self.query}{self.timestamp}{uuid.uuid4().hex[:8]}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'answer': self.answer,
            'memory_influences': [m.to_dict() for m in self.memory_influences],
            'memory_enabled': self.memory_enabled,
            'response_metadata': self.response_metadata,
            'timestamp': self.timestamp,
            'interaction_id': self.interaction_id
        }
    
    def explain(self) -> str:
        """Generate human-readable explanation of memory influence."""
        if not self.memory_influences:
            return "No memories were used to generate this response."
        
        lines = ["## Memory Influences", ""]
        
        for i, mem in enumerate(self.memory_influences, 1):
            lines.append(f"### Memory {i} ({mem.memory_type})")
            lines.append(f"**ID:** {mem.memory_id}")
            lines.append(f"**Content Preview:** {mem.content_preview[:200]}...")
            lines.append(f"**Similarity Score:** {mem.similarity_score:.3f}")
            
            if mem.importance_score is not None:
                lines.append(f"**Importance Score:** {mem.importance_score:.3f}")
            if mem.confidence_score is not None:
                lines.append(f"**Confidence Score:** {mem.confidence_score:.3f}")
            
            lines.append(f"**Why Selected:** {mem.contribution_reason}")
            lines.append("")
        
        return "\n".join(lines)


class ReasoningAgent:
    """
    The core reasoning agent that orchestrates the lifelong learning system.
    
    This agent:
    1. Receives queries and generates embeddings
    2. Retrieves relevant memories from both vector and synaptic stores
    3. Merges and ranks retrieved context
    4. Generates grounded responses using the frozen LLM
    5. Processes user feedback to update memories
    6. Persists all state to disk
    
    The agent maintains a conversation history for context but the
    real "learning" happens in the synaptic memory system.
    
    Usage:
        agent = ReasoningAgent(
            llm_provider="openai",
            persist_dir="./memory_data"
        )
        response = agent.process_query("What is machine learning?")
        agent.handle_feedback(response.interaction_id, "correct")
    """
    
    DEFAULT_SYSTEM_PROMPT = """You are an intelligent assistant with access to a sophisticated long-term memory system.

You have been provided with relevant memories retrieved from your knowledge base. These memories include:
- Factual knowledge (from vector memory)
- Past experiences and interactions (from synaptic memory)

Guidelines:
1. Use the provided memory context to inform your response
2. Prioritize high-confidence memories
3. If memories conflict, prefer more recent or higher-importance ones
4. Acknowledge when you're uncertain or lack sufficient context
5. Be concise, accurate, and helpful

Remember: You learn from every interaction. Your responses may be stored as new memories."""
    
    def __init__(
        self,
        llm_provider: str = "openai",
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        embedding_provider: str = "local",
        persist_dir: str = "./memory_data",
        vector_top_k: int = 5,
        synaptic_top_k: int = 5,
        system_prompt: Optional[str] = None,
        auto_save: bool = True
    ):
        """
        Initialize the reasoning agent.
        
        Args:
            llm_provider: LLM provider ("openai", "anthropic", "mock")
            llm_model: Optional model override
            llm_api_key: Optional API key
            embedding_provider: Embedding provider ("local" or "openai")
            persist_dir: Directory for memory persistence
            vector_top_k: Number of vector memories to retrieve
            synaptic_top_k: Number of synaptic memories to retrieve
            system_prompt: Optional custom system prompt
            auto_save: Whether to auto-save after each interaction
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        self.vector_top_k = vector_top_k
        self.synaptic_top_k = synaptic_top_k
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.auto_save = auto_save
        
        # Memory enabled by default
        self.memory_enabled = True
        
        # Initialize components
        logger.info("Initializing Reasoning Agent components...")
        
        # Embedding engine (shared across memory systems)
        self.embedding_engine = EmbeddingEngine(provider=embedding_provider)
        
        # LLM (frozen reasoning engine)
        self.llm = create_llm(
            provider=llm_provider,
            model=llm_model,
            api_key=llm_api_key
        )
        
        # Vector memory (long-term semantic)
        self.vector_memory = VectorMemory(
            embedding_engine=self.embedding_engine,
            persist_dir=str(self.persist_dir / "vector")
        )
        
        # Synaptic memory (experiential, with plasticity)
        self.synaptic_memory = SynapticMemory(
            embedding_engine=self.embedding_engine,
            persist_path=str(self.persist_dir / "synaptic" / "memory.json")
        )
        
        # Web search engine for real-time information
        try:
            self.web_search = WebSearchEngine(backend="duckduckgo")
            self.web_search_enabled = True
        except Exception as e:
            logger.warning(f"Web search initialization failed: {e}")
            self.web_search = None
            self.web_search_enabled = False
        
        # Interaction history
        self.interaction_history: List[AgentResponse] = []
        self._load_history()
        
        # Statistics
        self.stats = {
            'total_queries': 0,
            'memory_hits': 0,
            'web_searches': 0,
            'feedback_received': 0,
            'positive_feedback': 0,
            'negative_feedback': 0
        }
        self._load_stats()
        
        logger.info(
            f"Reasoning Agent initialized: "
            f"LLM={self.llm.model_name}, "
            f"Vector memories={self.vector_memory.count()}, "
            f"Synaptic memories={self.synaptic_memory.count()}"
        )
    
    def process_query(
        self,
        query: str,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> AgentResponse:
        """
        Process a user query through the full reasoning pipeline.
        
        Pipeline:
        1. Generate query embedding
        2. Retrieve from vector memory (semantic)
        3. Retrieve from synaptic memory (experiential)
        4. Merge and rank context
        5. Generate response with LLM
        6. Create memory of this interaction
        7. Return explainable response
        
        Args:
            query: User's question or request
            temperature: LLM temperature
            max_tokens: Maximum response tokens
            
        Returns:
            AgentResponse with answer and memory influences
        """
        self.stats['total_queries'] += 1
        
        # Generate embedding for the query
        query_embedding = self.embedding_engine.embed_single(query)
        
        memory_influences: List[MemoryInfluence] = []
        contexts: List[str] = []
        
        if self.memory_enabled:
            # Retrieve from vector memory
            vector_results = self.vector_memory.search(
                query=query,
                top_k=self.vector_top_k
            )
            
            for doc, score in vector_results:
                contexts.append(doc.content)
                memory_influences.append(MemoryInfluence(
                    memory_id=doc.id,
                    content_preview=doc.content[:300],
                    memory_type="vector",
                    similarity_score=score,
                    contribution_reason=f"Semantic similarity: {score:.3f}"
                ))
            
            # Retrieve from synaptic memory
            synaptic_results = self.synaptic_memory.retrieve(
                query=query,
                top_k=self.synaptic_top_k
            )
            
            for mem, scores in synaptic_results:
                contexts.append(mem.content)
                memory_influences.append(MemoryInfluence(
                    memory_id=mem.id,
                    content_preview=mem.content[:300],
                    memory_type="synaptic",
                    similarity_score=scores['similarity'],
                    importance_score=scores['importance'],
                    confidence_score=scores['confidence'],
                    contribution_reason=(
                        f"Composite score: {scores['composite']:.3f} "
                        f"(sim={scores['similarity']:.2f}, "
                        f"imp={scores['importance']:.2f}, "
                        f"conf={scores['confidence']:.2f})"
                    )
                ))
            
            if contexts:
                self.stats['memory_hits'] += 1
        
        # Web search for current/real-time information
        if self.web_search_enabled and self.web_search and self._needs_web_search(query):
            try:
                web_results = self.web_search.search(query, num_results=3)
                if web_results:  # Only increment if we got results
                    self.stats['web_searches'] += 1
                    
                    for result in web_results:
                        web_context = f"[Current Web Information]\nTitle: {result.title}\nContent: {result.snippet}\nSource: {result.url}\nDate: {datetime.now().strftime('%Y-%m-%d')}"
                        contexts.append(web_context)
                        memory_influences.append(MemoryInfluence(
                            memory_id=f"web_{hashlib.sha256(result.url.encode()).hexdigest()[:8]}",
                            content_preview=result.snippet[:300],
                            memory_type="web",
                            similarity_score=0.95,  # High score for current info
                            contribution_reason=f"Current web information from {result.source}"
                        ))
                    
                    # Store web results in memory for future use
                    self._store_web_results(query, web_results)
                else:
                    logger.info(f"No web results found for: {query}")
                    
            except Exception as e:
                logger.warning(f"Web search failed: {e}")
        
        # Generate response with LLM
        if contexts:
            llm_response = self.llm.generate_with_context(
                query=query,
                context=contexts,
                system_prompt=self.system_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
        else:
            llm_response = self.llm.generate(
                prompt=query,
                system_prompt=self.system_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )
        
        # Create agent response
        response = AgentResponse(
            query=query,
            answer=llm_response.content,
            memory_influences=memory_influences,
            memory_enabled=self.memory_enabled,
            response_metadata={
                'model': llm_response.model,
                'token_usage': llm_response.usage,
                'contexts_used': len(contexts),
                'temperature': temperature
            }
        )
        
        # Store interaction as synaptic memory
        if self.memory_enabled:
            self._store_interaction(response)
        
        # Add to history
        self.interaction_history.append(response)
        
        # Auto-save
        if self.auto_save:
            self.save()
        
        return response
    
    def _needs_web_search(self, query: str) -> bool:
        """Determine if query needs web search for current information."""
        query_lower = query.lower()
        
        # Always search for news, current events, and recent information
        current_keywords = [
            'news', 'today', 'now', 'current', 'latest', 'recent', 
            'happening', 'right now', 'what is going on', 'breaking',
            'live', 'trending', 'update', '2024', '2025',
            'tomorrow', 'what will happen', 'future', 'upcoming'
        ]
        
        # Check for current event keywords
        for keyword in current_keywords:
            if keyword in query_lower:
                return True
        
        # Search for specific topics that need current info
        search_topics = ['gemini', 'ai model', 'google', 'openai', 'chatgpt']
        for topic in search_topics:
            if topic in query_lower:
                return True
        
        return False
    
    def _store_web_results(self, query: str, results: List[SearchResult]) -> None:
        """Store web search results in vector memory for future use."""
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        for i, result in enumerate(results):
            content = f"""[Web Search Result - {datetime.now().strftime('%Y-%m-%d %H:%M')}]
Query: {query}
Title: {result.title}
Content: {result.snippet}
URL: {result.url}
Retrieved: {datetime.now().isoformat()}"""
            
            doc_id = f"web_{timestamp}_{i}"
            try:
                self.vector_memory.add(
                    doc_id=doc_id,
                    content=content,
                    metadata={
                        'source': 'web_search',
                        'url': result.url,
                        'query': query,
                        'retrieved_at': datetime.now().isoformat(),
                        'title': result.title
                    },
                    category='web_search'
                )
                logger.debug(f"Stored web result: {result.title}")
            except Exception as e:
                logger.warning(f"Failed to store web result {doc_id}: {e}")
    
    def search_web(self, query: str, num_results: int = 5) -> str:
        """Manually search the web and get formatted results."""
        if not self.web_search:
            return "Web search is not available."
            
        try:
            results = self.web_search.search(query, num_results)
        except Exception as e:
            logger.error(f"Web search failed: {e}")
            return f"Web search failed: {e}"
        
        if not results:
            return "No current information found for your query."
        
        output = [f"## Current Information: {query}\n"]
        for i, r in enumerate(results, 1):
            output.append(f"**{i}. {r.title}**")
            output.append(f"{r.snippet}")
            output.append(f"*Source: {r.url}*")
            output.append(f"*Retrieved: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")
        
        # Store in memory
        self._store_web_results(query, results)
        self.stats['web_searches'] += 1
        
        return "\n".join(output)
    
    def _store_interaction(self, response: AgentResponse) -> None:
        """Store the interaction as a synaptic memory."""
        # Create Q&A format content
        content = f"""Q: {response.query}

A: {response.answer}

[Interaction ID: {response.interaction_id}]
[Timestamp: {response.timestamp}]
[Memories Used: {len(response.memory_influences)}]"""
        
        self.synaptic_memory.add(
            memory_id=response.interaction_id,
            content=content,
            memory_type="qa",
            initial_importance=0.5,
            initial_confidence=0.7,
            metadata={
                'query': response.query,
                'memories_used': [m.memory_id for m in response.memory_influences]
            }
        )
    
    def handle_feedback(
        self,
        interaction_id: str,
        feedback: str,  # "correct", "incorrect", "critical"
        correction: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process user feedback to update memory.
        
        This is a KEY mechanism for continuous learning:
        - "correct": Strengthen the memory
        - "incorrect": Weaken the memory, store correction
        - "critical": Mark as critical, high importance
        
        Args:
            interaction_id: ID of the interaction to update
            feedback: Feedback type
            correction: Optional correction text for incorrect answers
            
        Returns:
            Dict with update details
        """
        self.stats['feedback_received'] += 1
        
        updates = {
            'interaction_id': interaction_id,
            'feedback': feedback,
            'updates': []
        }
        
        # Update the interaction memory itself
        memory = self.synaptic_memory.get(interaction_id)
        if memory:
            old_importance = memory.importance_score
            old_confidence = memory.confidence_score
            
            self.synaptic_memory.update_on_feedback(
                memory_id=interaction_id,
                feedback=feedback,
                additional_context=correction
            )
            
            updates['updates'].append({
                'memory_id': interaction_id,
                'old_importance': old_importance,
                'new_importance': memory.importance_score,
                'old_confidence': old_confidence,
                'new_confidence': memory.confidence_score
            })
            
            if feedback == "correct":
                self.stats['positive_feedback'] += 1
            elif feedback == "incorrect":
                self.stats['negative_feedback'] += 1
        
        # Find the interaction in history to get influenced memories
        for hist in reversed(self.interaction_history):
            if hist.interaction_id == interaction_id:
                # Update all memories that influenced this response
                for influence in hist.memory_influences:
                    if influence.memory_type == "synaptic":
                        mem = self.synaptic_memory.get(influence.memory_id)
                        if mem and mem.id != interaction_id:
                            old_imp = mem.importance_score
                            self.synaptic_memory.update_on_feedback(
                                memory_id=influence.memory_id,
                                feedback=feedback
                            )
                            updates['updates'].append({
                                'memory_id': influence.memory_id,
                                'old_importance': old_imp,
                                'new_importance': mem.importance_score
                            })
                break
        
        # If correction provided, store as new memory
        if correction and feedback == "incorrect":
            correction_id = f"correction_{interaction_id}"
            self.synaptic_memory.add(
                memory_id=correction_id,
                content=f"Correction: {correction}",
                memory_type="correction",
                initial_importance=0.7,
                initial_confidence=0.8,
                metadata={'corrects': interaction_id}
            )
            updates['correction_stored'] = correction_id
        
        if self.auto_save:
            self.save()
        
        logger.info(
            f"Processed feedback '{feedback}' for {interaction_id}: "
            f"{len(updates['updates'])} memories updated"
        )
        
        return updates
    
    def add_knowledge(
        self,
        content: str,
        doc_id: Optional[str] = None,
        category: str = "document",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add knowledge to the vector memory.
        
        Use this to populate the knowledge base with documents,
        facts, or other reference material.
        
        Args:
            content: The knowledge content
            doc_id: Optional document ID
            category: Category for organization
            metadata: Optional metadata
            
        Returns:
            The document ID
        """
        if doc_id is None:
            doc_id = f"doc_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(self.vector_memory.documents)}"
        
        self.vector_memory.add(
            doc_id=doc_id,
            content=content,
            metadata=metadata,
            category=category
        )
        
        if self.auto_save:
            self.save()
        
        return doc_id
    
    def add_experience(
        self,
        content: str,
        experience_id: Optional[str] = None,
        experience_type: str = "insight",
        importance: float = 0.5,
        is_critical: bool = False
    ) -> str:
        """
        Add an experience directly to synaptic memory.
        
        Use this to add insights, learnings, or important
        experiences that should be remembered.
        
        Args:
            content: The experience content
            experience_id: Optional ID
            experience_type: Type (insight, lesson, critical)
            importance: Initial importance score
            is_critical: Whether this is critical knowledge
            
        Returns:
            The experience ID
        """
        if experience_id is None:
            experience_id = f"exp_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(self.synaptic_memory.memories)}"
        
        self.synaptic_memory.add(
            memory_id=experience_id,
            content=content,
            memory_type=experience_type,
            initial_importance=importance,
            is_critical=is_critical
        )
        
        if self.auto_save:
            self.save()
        
        return experience_id
    
    def toggle_memory(self, enabled: bool) -> None:
        """Enable or disable memory retrieval."""
        self.memory_enabled = enabled
        logger.info(f"Memory {'enabled' if enabled else 'disabled'}")
    
    def apply_decay(self) -> Dict[str, Any]:
        """
        Apply time-based decay to synaptic memories.
        
        Should be called periodically (e.g., daily) to implement
        natural forgetting of unused memories.
        
        Returns:
            Decay statistics
        """
        decay_results = self.synaptic_memory.apply_time_decay()
        
        if self.auto_save:
            self.save()
        
        return {
            'memories_decayed': len(decay_results),
            'avg_importance_after': np.mean(list(decay_results.values())) if decay_results else 0
        }
    
    def prune_memories(
        self,
        importance_threshold: float = 0.15,
        min_age_days: float = 7.0
    ) -> int:
        """
        Prune low-importance memories.
        
        Args:
            importance_threshold: Memories below this are pruned
            min_age_days: Only prune memories older than this
            
        Returns:
            Number of pruned memories
        """
        pruned = self.synaptic_memory.prune_low_importance(
            threshold=importance_threshold,
            min_age_days=min_age_days
        )
        
        if self.auto_save:
            self.save()
        
        return pruned
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get combined memory statistics."""
        return {
            'vector_memory': self.vector_memory.get_stats(),
            'synaptic_memory': self.synaptic_memory.get_stats(),
            'agent_stats': self.stats,
            'interaction_history_length': len(self.interaction_history)
        }
    
    def get_top_memories(
        self,
        n: int = 10,
        memory_type: str = "synaptic"
    ) -> List[Dict[str, Any]]:
        """Get top memories by importance."""
        if memory_type == "synaptic":
            memories = self.synaptic_memory.get_top_memories(n, by="importance")
            return [
                {
                    'id': m.id,
                    'content': m.content[:200] + "..." if len(m.content) > 200 else m.content,
                    'importance': m.importance_score,
                    'confidence': m.confidence_score,
                    'usage_count': m.usage_count,
                    'type': m.memory_type
                }
                for m in memories
            ]
        else:
            # For vector memory, return most recent
            docs = list(self.vector_memory.documents.values())[:n]
            return [
                {
                    'id': d.id,
                    'content': d.content[:200] + "...",
                    'category': d.category,
                    'created_at': d.created_at
                }
                for d in docs
            ]
    
    def save(self) -> None:
        """Save all memory state to disk."""
        try:
            self.vector_memory.save()
            self.synaptic_memory.save()
            self._save_history()
            self._save_stats()
            logger.debug("Agent state saved")
        except Exception as e:
            logger.error(f"Failed to save agent state: {e}")
    
    def _save_history(self) -> None:
        """Save interaction history."""
        history_path = self.persist_dir / "interaction_history.json"
        
        # Only keep last 1000 interactions to prevent bloat
        recent_history = self.interaction_history[-1000:]
        
        try:
            with open(history_path, 'w') as f:
                json.dump(
                    [h.to_dict() for h in recent_history],
                    f,
                    indent=2
                )
        except (IOError, OSError, json.JSONEncodeError) as e:
            logger.error(f"Failed to save interaction history: {e}")
    
    def _load_history(self) -> None:
        """Load interaction history."""
        history_path = self.persist_dir / "interaction_history.json"
        
        if history_path.exists():
            try:
                with open(history_path, 'r') as f:
                    data = json.load(f)
                
                for item in data:
                    influences = [
                        MemoryInfluence(**m) 
                        for m in item.get('memory_influences', [])
                    ]
                    item['memory_influences'] = influences
                    self.interaction_history.append(AgentResponse(**item))
                
                logger.info(f"Loaded {len(self.interaction_history)} interactions")
            except (IOError, OSError, json.JSONDecodeError, TypeError) as e:
                logger.warning(f"Failed to load interaction history: {e}")
                self.interaction_history = []
    
    def _save_stats(self) -> None:
        """Save agent statistics."""
        stats_path = self.persist_dir / "agent_stats.json"
        try:
            with open(stats_path, 'w') as f:
                json.dump(self.stats, f, indent=2)
        except (IOError, OSError, json.JSONEncodeError) as e:
            logger.error(f"Failed to save stats: {e}")
    
    def _load_stats(self) -> None:
        """Load agent statistics."""
        stats_path = self.persist_dir / "agent_stats.json"
        if stats_path.exists():
            try:
                with open(stats_path, 'r') as f:
                    loaded_stats = json.load(f)
                    self.stats.update(loaded_stats)
            except (IOError, OSError, json.JSONDecodeError) as e:
                logger.warning(f"Failed to load stats: {e}")
    
    def clear_all(self) -> None:
        """Clear all memories and history (use with caution!)."""
        self.vector_memory.clear()
        self.synaptic_memory.clear()
        self.interaction_history.clear()
        self.stats = {
            'total_queries': 0,
            'memory_hits': 0,
            'web_searches': 0,
            'feedback_received': 0,
            'positive_feedback': 0,
            'negative_feedback': 0
        }
        self.save()
        logger.warning("All agent memory cleared!")
    
    def export_memories(self, filepath: str) -> None:
        """Export all memories to a JSON file."""
        export_data = {
            'exported_at': datetime.now().isoformat(),
            'vector_memories': {
                doc_id: doc.to_dict()
                for doc_id, doc in self.vector_memory.documents.items()
            },
            'synaptic_memories': {
                mem_id: mem.to_dict()
                for mem_id, mem in self.synaptic_memory.memories.items()
            },
            'stats': self.stats
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Memories exported to {filepath}")
    
    def compare_with_without_memory(
        self,
        query: str
    ) -> Dict[str, AgentResponse]:
        """
        Compare responses with and without memory.
        
        Useful for demonstrating the value of the memory system.
        
        Args:
            query: Query to test
            
        Returns:
            Dict with 'with_memory' and 'without_memory' responses
        """
        original_state = self.memory_enabled
        
        try:
            # Response with memory
            self.memory_enabled = True
            with_memory = self.process_query(query)
            
            # Response without memory
            self.memory_enabled = False
            without_memory = self.process_query(query)
            
            return {
                'with_memory': with_memory,
                'without_memory': without_memory
            }
        finally:
            # Always restore original state
            self.memory_enabled = original_state

