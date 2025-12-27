"""
Evaluation Metrics for Lifelong Intelligence AI
=================================================

This module provides comprehensive metrics to evaluate the
effectiveness of the memory-augmented learning system.

Key Metrics:
1. Memory Retention Score - How well memories are retained
2. Answer Improvement - Quality improvement over repeated queries
3. Latency Improvement - Response time with cached memories
4. Memory Comparison - With vs without memory performance

These metrics help demonstrate that the system genuinely learns
and improves over time without retraining.
"""

import time
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class QueryRecord:
    """Record of a single query and its evaluation."""
    query: str
    query_hash: str
    response: str
    memory_used: bool
    memories_retrieved: int
    response_time_ms: float
    feedback: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'query_hash': self.query_hash,
            'response': self.response,
            'memory_used': self.memory_used,
            'memories_retrieved': self.memories_retrieved,
            'response_time_ms': self.response_time_ms,
            'feedback': self.feedback,
            'timestamp': self.timestamp
        }


class MemoryRetentionScore:
    """
    Measures how well memories are retained and used over time.
    
    Retention Score = (Active Memories / Total Created) * 
                      (Avg Importance / Initial Importance)
    
    A high score indicates memories are being maintained and strengthened.
    A low score suggests memories are being forgotten or unused.
    """
    
    def __init__(self):
        self.initial_counts: Dict[str, int] = {}
        self.importance_history: Dict[str, List[float]] = defaultdict(list)
    
    def record_memory_state(
        self,
        memory_id: str,
        importance: float,
        is_active: bool = True
    ) -> None:
        """Record the current state of a memory."""
        if memory_id not in self.initial_counts:
            self.initial_counts[memory_id] = 1
        
        if is_active:
            self.importance_history[memory_id].append(importance)
    
    def calculate_retention_score(
        self,
        current_memories: Dict[str, float]  # id -> importance
    ) -> Dict[str, Any]:
        """
        Calculate the overall retention score.
        
        Args:
            current_memories: Current memory IDs and their importance scores
            
        Returns:
            Dict with retention metrics
        """
        if not self.initial_counts:
            return {
                'retention_rate': 1.0,
                'avg_importance': 0.5,
                'composite_score': 0.5,
                'memories_tracked': 0
            }
        
        total_created = len(self.initial_counts)
        active_count = len(current_memories)
        
        retention_rate = active_count / total_created if total_created > 0 else 0
        
        # Calculate importance trajectory
        importance_values = list(current_memories.values())
        avg_importance = np.mean(importance_values) if importance_values else 0.5
        
        # Composite score
        composite = 0.6 * retention_rate + 0.4 * avg_importance
        
        return {
            'retention_rate': retention_rate,
            'avg_importance': avg_importance,
            'composite_score': composite,
            'memories_tracked': total_created,
            'active_memories': active_count
        }
    
    def get_importance_trends(
        self,
        memory_id: str
    ) -> Optional[Dict[str, Any]]:
        """Get importance trend for a specific memory."""
        if memory_id not in self.importance_history:
            return None
        
        history = self.importance_history[memory_id]
        if len(history) < 2:
            return {'trend': 'stable', 'values': history}
        
        # Calculate trend
        start_avg = np.mean(history[:len(history)//2])
        end_avg = np.mean(history[len(history)//2:])
        
        if end_avg > start_avg * 1.1:
            trend = 'increasing'
        elif end_avg < start_avg * 0.9:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'start_importance': history[0],
            'current_importance': history[-1],
            'change': history[-1] - history[0],
            'observations': len(history)
        }


class AnswerImprovementTracker:
    """
    Tracks whether answers improve for repeated queries.
    
    When the same or similar question is asked multiple times,
    we expect:
    1. More memory retrievals (learning from past)
    2. Better feedback scores
    3. Faster response times
    
    This demonstrates genuine learning without retraining.
    """
    
    def __init__(self):
        # Query hash -> list of records
        self.query_history: Dict[str, List[QueryRecord]] = defaultdict(list)
        self.feedback_scores: Dict[str, List[int]] = defaultdict(list)
    
    def _hash_query(self, query: str) -> str:
        """Generate a normalized hash for query deduplication."""
        import hashlib
        normalized = query.lower().strip()
        return hashlib.sha256(normalized.encode()).hexdigest()[:12]
    
    def record_query(
        self,
        query: str,
        response: str,
        memory_used: bool,
        memories_retrieved: int,
        response_time_ms: float
    ) -> str:
        """
        Record a query for improvement tracking.
        
        Returns:
            Query hash for later feedback association
        """
        query_hash = self._hash_query(query)
        
        record = QueryRecord(
            query=query,
            query_hash=query_hash,
            response=response,
            memory_used=memory_used,
            memories_retrieved=memories_retrieved,
            response_time_ms=response_time_ms
        )
        
        self.query_history[query_hash].append(record)
        
        return query_hash
    
    def record_feedback(
        self,
        query_hash: str,
        feedback: str  # "correct", "incorrect", "neutral"
    ) -> None:
        """Record feedback for a query."""
        if query_hash in self.query_history:
            records = self.query_history[query_hash]
            if records:
                records[-1].feedback = feedback
                
                # Convert to numeric score
                score = {'correct': 1, 'incorrect': -1, 'neutral': 0}.get(feedback, 0)
                self.feedback_scores[query_hash].append(score)
    
    def get_improvement_for_query(
        self,
        query: str
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze improvement for a specific query.
        
        Args:
            query: The query to analyze
            
        Returns:
            Improvement metrics or None if insufficient data
        """
        query_hash = self._hash_query(query)
        records = self.query_history.get(query_hash, [])
        
        if len(records) < 2:
            return None
        
        # Calculate metrics
        first = records[0]
        last = records[-1]
        
        # Memory usage improvement
        memory_improvement = (
            last.memories_retrieved - first.memories_retrieved
        )
        
        # Response time improvement (negative is better)
        time_improvement = first.response_time_ms - last.response_time_ms
        time_improvement_pct = (
            (time_improvement / first.response_time_ms) * 100
            if first.response_time_ms > 0 else 0
        )
        
        # Feedback improvement
        feedback_history = self.feedback_scores.get(query_hash, [])
        if len(feedback_history) >= 2:
            early_avg = np.mean(feedback_history[:len(feedback_history)//2])
            late_avg = np.mean(feedback_history[len(feedback_history)//2:])
            feedback_improvement = late_avg - early_avg
        else:
            feedback_improvement = 0
        
        return {
            'query': query,
            'times_asked': len(records),
            'memory_improvement': memory_improvement,
            'time_improvement_ms': time_improvement,
            'time_improvement_pct': time_improvement_pct,
            'feedback_improvement': feedback_improvement,
            'first_response_time': first.response_time_ms,
            'latest_response_time': last.response_time_ms,
            'first_memories_used': first.memories_retrieved,
            'latest_memories_used': last.memories_retrieved
        }
    
    def get_overall_improvement(self) -> Dict[str, Any]:
        """Get aggregate improvement across all repeated queries."""
        repeated_queries = [
            qh for qh, records in self.query_history.items()
            if len(records) >= 2
        ]
        
        if not repeated_queries:
            return {
                'repeated_query_count': 0,
                'avg_time_improvement_pct': 0,
                'avg_memory_improvement': 0,
                'avg_feedback_improvement': 0
            }
        
        improvements = []
        for qh in repeated_queries:
            records = self.query_history[qh]
            first, last = records[0], records[-1]
            
            time_imp = (
                (first.response_time_ms - last.response_time_ms) / 
                first.response_time_ms * 100
                if first.response_time_ms > 0 else 0
            )
            mem_imp = last.memories_retrieved - first.memories_retrieved
            
            improvements.append({
                'time': time_imp,
                'memory': mem_imp
            })
        
        return {
            'repeated_query_count': len(repeated_queries),
            'avg_time_improvement_pct': np.mean([i['time'] for i in improvements]),
            'avg_memory_improvement': np.mean([i['memory'] for i in improvements]),
            'total_queries_tracked': sum(
                len(r) for r in self.query_history.values()
            )
        }


class LatencyTracker:
    """
    Tracks response latency and cache benefits.
    
    Measures:
    - Cold start latency (first query)
    - Warm latency (cached embeddings)
    - Memory retrieval overhead
    - LLM generation time
    """
    
    def __init__(self):
        self.latency_records: List[Dict[str, Any]] = []
    
    def start_timing(self) -> Dict[str, float]:
        """Start timing a request. Returns timing context."""
        return {
            'start': time.time(),
            'embed_start': 0,
            'embed_end': 0,
            'retrieve_start': 0,
            'retrieve_end': 0,
            'generate_start': 0,
            'generate_end': 0
        }
    
    def record_phase(
        self,
        timing: Dict[str, float],
        phase: str,
        is_start: bool = True
    ) -> None:
        """Record timing for a specific phase."""
        key = f"{phase}_{'start' if is_start else 'end'}"
        timing[key] = time.time()
    
    def finish_timing(
        self,
        timing: Dict[str, float],
        memory_used: bool,
        cache_hit: bool = False
    ) -> Dict[str, Any]:
        """Complete timing and record metrics."""
        timing['end'] = time.time()
        
        total_ms = (timing['end'] - timing['start']) * 1000
        
        embed_ms = (
            (timing.get('embed_end', 0) - timing.get('embed_start', 0)) * 1000
            if timing.get('embed_start') else 0
        )
        retrieve_ms = (
            (timing.get('retrieve_end', 0) - timing.get('retrieve_start', 0)) * 1000
            if timing.get('retrieve_start') else 0
        )
        generate_ms = (
            (timing.get('generate_end', 0) - timing.get('generate_start', 0)) * 1000
            if timing.get('generate_start') else 0
        )
        
        record = {
            'total_ms': total_ms,
            'embed_ms': embed_ms,
            'retrieve_ms': retrieve_ms,
            'generate_ms': generate_ms,
            'memory_used': memory_used,
            'cache_hit': cache_hit,
            'timestamp': datetime.now().isoformat()
        }
        
        self.latency_records.append(record)
        return record
    
    def get_latency_stats(self) -> Dict[str, Any]:
        """Get aggregate latency statistics."""
        if not self.latency_records:
            return {
                'avg_total_ms': 0,
                'avg_with_memory_ms': 0,
                'avg_without_memory_ms': 0,
                'cache_hit_rate': 0,
                'total_requests': 0
            }
        
        with_memory = [
            r['total_ms'] for r in self.latency_records
            if r['memory_used']
        ]
        without_memory = [
            r['total_ms'] for r in self.latency_records
            if not r['memory_used']
        ]
        cache_hits = [r for r in self.latency_records if r.get('cache_hit')]
        
        return {
            'avg_total_ms': np.mean([r['total_ms'] for r in self.latency_records]),
            'avg_with_memory_ms': np.mean(with_memory) if with_memory else 0,
            'avg_without_memory_ms': np.mean(without_memory) if without_memory else 0,
            'memory_overhead_ms': (
                np.mean(with_memory) - np.mean(without_memory)
                if with_memory and without_memory else 0
            ),
            'cache_hit_rate': len(cache_hits) / len(self.latency_records),
            'total_requests': len(self.latency_records),
            'p95_latency_ms': np.percentile(
                [r['total_ms'] for r in self.latency_records], 95
            ) if self.latency_records else 0
        }


class MemoryComparison:
    """
    Compares performance with memory ON vs OFF.
    
    This is crucial for demonstrating the value of the memory system.
    Shows measurable improvements when memory is enabled.
    """
    
    def __init__(self):
        self.comparisons: List[Dict[str, Any]] = []
    
    def record_comparison(
        self,
        query: str,
        with_memory_response: str,
        without_memory_response: str,
        with_memory_time_ms: float,
        without_memory_time_ms: float,
        with_memory_contexts: int,
        feedback: Optional[str] = None
    ) -> Dict[str, Any]:
        """Record a comparison between memory ON and OFF."""
        comparison = {
            'query': query,
            'with_memory': {
                'response': with_memory_response,
                'time_ms': with_memory_time_ms,
                'contexts_used': with_memory_contexts
            },
            'without_memory': {
                'response': without_memory_response,
                'time_ms': without_memory_time_ms
            },
            'feedback': feedback,
            'timestamp': datetime.now().isoformat()
        }
        
        self.comparisons.append(comparison)
        return comparison
    
    def add_feedback(self, index: int, preferred: str) -> None:
        """Add feedback on which response was preferred."""
        if 0 <= index < len(self.comparisons):
            self.comparisons[index]['feedback'] = preferred
    
    def get_comparison_stats(self) -> Dict[str, Any]:
        """Get aggregate comparison statistics."""
        if not self.comparisons:
            return {
                'total_comparisons': 0,
                'memory_preferred_pct': 0,
                'avg_time_difference_ms': 0
            }
        
        memory_preferred = sum(
            1 for c in self.comparisons
            if c.get('feedback') == 'with_memory'
        )
        no_memory_preferred = sum(
            1 for c in self.comparisons
            if c.get('feedback') == 'without_memory'
        )
        
        time_diffs = [
            c['with_memory']['time_ms'] - c['without_memory']['time_ms']
            for c in self.comparisons
        ]
        
        return {
            'total_comparisons': len(self.comparisons),
            'memory_preferred_count': memory_preferred,
            'no_memory_preferred_count': no_memory_preferred,
            'memory_preferred_pct': (
                memory_preferred / len(self.comparisons) * 100
                if self.comparisons else 0
            ),
            'avg_time_difference_ms': np.mean(time_diffs),
            'avg_contexts_used': np.mean([
                c['with_memory']['contexts_used']
                for c in self.comparisons
            ])
        }


class EvaluationMetrics:
    """
    Combined evaluation metrics manager.
    
    Provides a unified interface for all evaluation capabilities.
    """
    
    def __init__(self):
        self.retention = MemoryRetentionScore()
        self.improvement = AnswerImprovementTracker()
        self.latency = LatencyTracker()
        self.comparison = MemoryComparison()
    
    def get_full_report(
        self,
        current_memories: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            current_memories: Optional current memory state
            
        Returns:
            Complete evaluation report
        """
        report = {
            'generated_at': datetime.now().isoformat(),
            'metrics': {
                'retention': self.retention.calculate_retention_score(
                    current_memories or {}
                ),
                'improvement': self.improvement.get_overall_improvement(),
                'latency': self.latency.get_latency_stats(),
                'comparison': self.comparison.get_comparison_stats()
            }
        }
        
        # Add summary
        metrics = report['metrics']
        report['summary'] = {
            'memory_retention_score': metrics['retention']['composite_score'],
            'avg_improvement_pct': metrics['improvement']['avg_time_improvement_pct'],
            'memory_preferred_rate': metrics['comparison']['memory_preferred_pct'],
            'total_evaluations': (
                metrics['latency']['total_requests'] +
                metrics['comparison']['total_comparisons']
            )
        }
        
        return report
    
    def format_report(
        self,
        current_memories: Optional[Dict[str, float]] = None
    ) -> str:
        """Generate a formatted text report."""
        report = self.get_full_report(current_memories)
        
        lines = [
            "=" * 60,
            "LIFELONG INTELLIGENCE AI - EVALUATION REPORT",
            "=" * 60,
            f"Generated: {report['generated_at']}",
            "",
            "## MEMORY RETENTION",
            f"  Retention Rate: {report['metrics']['retention']['retention_rate']:.1%}",
            f"  Avg Importance: {report['metrics']['retention']['avg_importance']:.3f}",
            f"  Composite Score: {report['metrics']['retention']['composite_score']:.3f}",
            "",
            "## ANSWER IMPROVEMENT (Repeated Queries)",
            f"  Repeated Queries: {report['metrics']['improvement']['repeated_query_count']}",
            f"  Avg Time Improvement: {report['metrics']['improvement']['avg_time_improvement_pct']:.1f}%",
            f"  Avg Memory Improvement: {report['metrics']['improvement']['avg_memory_improvement']:.1f}",
            "",
            "## LATENCY",
            f"  Avg Total: {report['metrics']['latency']['avg_total_ms']:.0f}ms",
            f"  With Memory: {report['metrics']['latency']['avg_with_memory_ms']:.0f}ms",
            f"  Without Memory: {report['metrics']['latency']['avg_without_memory_ms']:.0f}ms",
            f"  Cache Hit Rate: {report['metrics']['latency']['cache_hit_rate']:.1%}",
            "",
            "## MEMORY COMPARISON",
            f"  Total Comparisons: {report['metrics']['comparison']['total_comparisons']}",
            f"  Memory Preferred: {report['metrics']['comparison']['memory_preferred_pct']:.1f}%",
            "",
            "=" * 60,
            "SUMMARY",
            "=" * 60,
            f"  Overall Memory Retention: {report['summary']['memory_retention_score']:.3f}",
            f"  System Learning Rate: {report['summary']['avg_improvement_pct']:.1f}%",
            f"  Memory Value Score: {report['summary']['memory_preferred_rate']:.1f}%",
            "=" * 60,
        ]
        
        return "\n".join(lines)

