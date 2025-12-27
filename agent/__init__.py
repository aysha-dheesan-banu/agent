# Agent package for Lifelong Intelligence AI
try:
    from .reasoning_agent import ReasoningAgent, AgentResponse
except ImportError:
    from agent.reasoning_agent import ReasoningAgent, AgentResponse

__all__ = ["ReasoningAgent", "AgentResponse"]

