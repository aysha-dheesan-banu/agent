# LLM package for Lifelong Intelligence AI
try:
    from .base_model import BaseLLM, OpenAILLM, AnthropicLLM
except ImportError:
    from llm.base_model import BaseLLM, OpenAILLM, AnthropicLLM

__all__ = ["BaseLLM", "OpenAILLM", "AnthropicLLM"]

