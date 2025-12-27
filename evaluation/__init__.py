# Evaluation package for Lifelong Intelligence AI
try:
    from .metrics import (
        EvaluationMetrics,
        MemoryRetentionScore,
        AnswerImprovementTracker,
        LatencyTracker,
        MemoryComparison
    )
except ImportError:
    from evaluation.metrics import (
        EvaluationMetrics,
        MemoryRetentionScore,
        AnswerImprovementTracker,
        LatencyTracker,
        MemoryComparison
    )

__all__ = [
    "EvaluationMetrics",
    "MemoryRetentionScore",
    "AnswerImprovementTracker",
    "LatencyTracker",
    "MemoryComparison"
]

