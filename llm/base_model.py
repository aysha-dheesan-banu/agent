"""
Base LLM Module (Frozen Reasoning Engine)
==========================================

This module wraps LLM providers as FROZEN reasoning engines.
The LLM is NEVER retrained or fine-tuned.

Key Design Principles:
- The LLM only provides reasoning capabilities
- All learning happens in the memory systems
- The LLM receives context from memory at inference time
- This separation enables lifelong learning without weight updates

Supported Providers:
- OpenAI (GPT-4, GPT-4o, etc.)
- Anthropic (Claude)
"""

import os
import logging
from typing import Optional, Dict, Any, List, Generator
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """
    Structured response from the LLM.
    
    Attributes:
        content: The generated text
        model: Model used for generation
        usage: Token usage statistics
        finish_reason: Why generation stopped
    """
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str = "stop"
    
    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.usage.get('total_tokens', 0)


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.
    
    This provides a unified interface for different LLM backends.
    All implementations should be treated as FROZEN - no training.
    """
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system instructions
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            LLMResponse object
        """
        pass
    
    @abstractmethod
    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """
        Generate response with retrieved context.
        
        This is the primary method for memory-augmented generation.
        
        Args:
            query: User query
            context: List of retrieved memory contexts
            system_prompt: Optional system instructions
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            LLMResponse object
        """
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass


class OpenAILLM(BaseLLM):
    """
    OpenAI GPT models wrapper.
    
    Supports GPT-4, GPT-4o, GPT-4o-mini, etc.
    """
    
    DEFAULT_SYSTEM_PROMPT = """You are an intelligent assistant with access to a long-term memory system.
You will be provided with relevant context retrieved from memory.
Use this context to provide accurate, grounded responses.

Guidelines:
- Prioritize information from the provided context
- If context is insufficient, acknowledge the limitation
- Be concise but thorough
- Cite which memory helped if relevant"""
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
        timeout: float = 60.0
    ):
        """
        Initialize OpenAI LLM.
        
        Args:
            model: Model name (gpt-4o, gpt-4o-mini, etc.)
            api_key: API key (defaults to OPENAI_API_KEY env var)
            organization: Optional organization ID
            timeout: Request timeout in seconds
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai not installed. Run: pip install openai")
        
        self._model = model
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            organization=organization,
            timeout=timeout
        )
        
        logger.info(f"Initialized OpenAI LLM: {model}")
    
    @property
    def model_name(self) -> str:
        return self._model
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate response from OpenAI."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        
        choice = response.choices[0]
        usage = {
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'total_tokens': response.usage.total_tokens
        }
        
        return LLMResponse(
            content=choice.message.content,
            model=response.model,
            usage=usage,
            finish_reason=choice.finish_reason
        )
    
    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate response with memory context."""
        # Build context-enhanced prompt
        context_block = self._format_context(context)
        
        enhanced_prompt = f"""## Retrieved Memory Context
{context_block}

## User Query
{query}

Please provide a response that leverages the relevant context above."""
        
        return self.generate(
            prompt=enhanced_prompt,
            system_prompt=system_prompt or self.DEFAULT_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    def _format_context(self, contexts: List[str]) -> str:
        """Format context list for the prompt."""
        if not contexts:
            return "(No relevant memories found)"
        
        formatted = []
        for i, ctx in enumerate(contexts, 1):
            formatted.append(f"[Memory {i}]\n{ctx}")
        
        return "\n\n".join(formatted)


class AnthropicLLM(BaseLLM):
    """
    Anthropic Claude models wrapper.
    
    Supports Claude 3.5 Sonnet, Claude 3 Opus, etc.
    """
    
    DEFAULT_SYSTEM_PROMPT = """You are an intelligent assistant with access to a long-term memory system.
You will be provided with relevant context retrieved from memory.
Use this context to provide accurate, grounded responses.

Guidelines:
- Prioritize information from the provided context
- If context is insufficient, acknowledge the limitation
- Be concise but thorough
- Cite which memory helped if relevant"""
    
    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        timeout: float = 60.0
    ):
        """
        Initialize Anthropic LLM.
        
        Args:
            model: Model name (claude-sonnet-4-20250514, etc.)
            api_key: API key (defaults to ANTHROPIC_API_KEY env var)
            timeout: Request timeout in seconds
        """
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("anthropic not installed. Run: pip install anthropic")
        
        self._model = model
        self.client = Anthropic(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            timeout=timeout
        )
        
        logger.info(f"Initialized Anthropic LLM: {model}")
    
    @property
    def model_name(self) -> str:
        return self._model
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate response from Claude."""
        response = self.client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            **kwargs
        )
        
        # Extract text from response
        content = response.content[0].text if response.content else ""
        
        usage = {
            'prompt_tokens': response.usage.input_tokens,
            'completion_tokens': response.usage.output_tokens,
            'total_tokens': response.usage.input_tokens + response.usage.output_tokens
        }
        
        return LLMResponse(
            content=content,
            model=response.model,
            usage=usage,
            finish_reason=response.stop_reason or "stop"
        )
    
    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate response with memory context."""
        context_block = self._format_context(context)
        
        enhanced_prompt = f"""## Retrieved Memory Context
{context_block}

## User Query
{query}

Please provide a response that leverages the relevant context above."""
        
        return self.generate(
            prompt=enhanced_prompt,
            system_prompt=system_prompt or self.DEFAULT_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    def _format_context(self, contexts: List[str]) -> str:
        """Format context list for the prompt."""
        if not contexts:
            return "(No relevant memories found)"
        
        formatted = []
        for i, ctx in enumerate(contexts, 1):
            formatted.append(f"[Memory {i}]\n{ctx}")
        
        return "\n\n".join(formatted)


class LocalLLM(BaseLLM):
    """
    Local LLM using transformers library.
    No API key needed - runs completely offline.
    """
    
    def __init__(self, model: str = "microsoft/DialoGPT-medium"):
        self._model = model
        self.tokenizer = None
        self.model_obj = None
        self._init_model()
        logger.info(f"Initialized Local LLM: {model}")
    
    def _init_model(self):
        """Initialize the local model."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(self._model)
            self.model_obj = AutoModelForCausalLM.from_pretrained(self._model)
            
            # Add pad token if missing
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
        except ImportError:
            logger.warning("transformers not installed. Using enhanced mock mode.")
            self.tokenizer = None
            self.model_obj = None
    
    @property
    def model_name(self) -> str:
        return self._model
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 150,
        **kwargs
    ) -> LLMResponse:
        """Generate response using local model or enhanced mock."""
        if self.model_obj and self.tokenizer:
            return self._generate_local(prompt, max_tokens, temperature)
        else:
            return self._generate_enhanced_mock(prompt)
    
    def _generate_local(self, prompt: str, max_tokens: int, temperature: float) -> LLMResponse:
        """Generate using actual local model."""
        try:
            import torch
            
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            
            with torch.no_grad():
                outputs = self.model_obj.generate(
                    inputs,
                    max_length=inputs.shape[1] + max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response[len(prompt):].strip()
            
            return LLMResponse(
                content=response,
                model=self._model,
                usage={
                    'prompt_tokens': inputs.shape[1],
                    'completion_tokens': len(response.split()),
                    'total_tokens': inputs.shape[1] + len(response.split())
                }
            )
        except Exception as e:
            logger.error(f"Local generation failed: {e}")
            return self._generate_enhanced_mock(prompt)
    
    def _generate_enhanced_mock(self, prompt: str) -> LLMResponse:
        """Enhanced mock responses without API."""
        prompt_lower = prompt.lower()
        
        # Knowledge-based responses
        if "capital" in prompt_lower and "france" in prompt_lower:
            response = "The capital of France is Paris."
        elif "python" in prompt_lower:
            response = "Python is a high-level programming language known for its simplicity and versatility."
        elif "machine learning" in prompt_lower or "ml" in prompt_lower:
            response = "Machine learning is a subset of AI that enables computers to learn from data without explicit programming."
        elif "gemini" in prompt_lower:
            response = "Gemini is Google's advanced AI model family designed for multimodal understanding and reasoning."
        elif "news" in prompt_lower or "today" in prompt_lower:
            response = "I can help you find current information. Please check reliable news sources for the latest updates."
        elif "hello" in prompt_lower or "hi" in prompt_lower:
            response = "Hello! I'm your AI assistant. How can I help you today?"
        elif "how are you" in prompt_lower:
            response = "I'm doing well, thank you! I'm here to help answer your questions and assist with various tasks."
        else:
            response = f"I understand you're asking about {prompt[:50]}. Let me help you with that based on my knowledge."
        
        return LLMResponse(
            content=response,
            model=self._model,
            usage={
                'prompt_tokens': len(prompt.split()),
                'completion_tokens': len(response.split()),
                'total_tokens': len(prompt.split()) + len(response.split())
            }
        )
    
    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 150,
        **kwargs
    ) -> LLMResponse:
        """Generate response with context."""
        if not context:
            return self.generate(query, system_prompt, temperature, max_tokens, **kwargs)
        
        # Use context to provide better answers
        context_text = "\n".join(context[:3])  # Use top 3 contexts
        
        # Create context-aware prompt
        enhanced_prompt = f"Based on this information:\n{context_text}\n\nQuestion: {query}\nAnswer:"
        
        if self.model_obj and self.tokenizer:
            return self._generate_local(enhanced_prompt, max_tokens, temperature)
        else:
            return self._generate_context_mock(query, context)
    
    def _generate_context_mock(self, query: str, context: List[str]) -> LLMResponse:
        """Generate mock response using context."""
        query_lower = query.lower()
        
        # Find relevant context
        relevant_info = ""
        for ctx in context:
            if any(word in ctx.lower() for word in query_lower.split()):
                relevant_info = ctx[:200]
                break
        
        if relevant_info:
            if "web" in relevant_info.lower() and "title:" in relevant_info:
                # Web search result
                lines = relevant_info.split('\n')
                title = next((line for line in lines if line.startswith('Title:')), '')
                content = next((line for line in lines if line.startswith('Content:')), '')
                response = f"Based on current information: {title.replace('Title:', '').strip()}. {content.replace('Content:', '').strip()}"
            else:
                response = f"Based on available information: {relevant_info}"
        else:
            response = self._generate_enhanced_mock(query).content
        
        return LLMResponse(
            content=response,
            model=self._model,
            usage={
                'prompt_tokens': len(query.split()) + sum(len(c.split()) for c in context),
                'completion_tokens': len(response.split()),
                'total_tokens': len(query.split()) + len(response.split())
            }
        )
    """
    Mock LLM for testing without API calls.
    
    Useful for development and testing the memory systems.
    """
    
    def __init__(self, model: str = "mock-model"):
        self._model = model
        logger.info("Initialized MockLLM for testing")
    
    @property
    def model_name(self) -> str:
        return self._model
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate mock response."""
        # Try to provide more realistic responses based on query patterns
        prompt_lower = prompt.lower()
        
        if "gemini" in prompt_lower:
            response = "Gemini typically refers to Google's AI model family. Gemini 3.0 would be an advanced version with improved capabilities in reasoning, coding, and multimodal understanding."
        elif "tomorrow" in prompt_lower or "future" in prompt_lower:
            response = "I cannot predict specific future events, but I can help you plan or discuss possibilities based on current trends and information."
        elif "how are you" in prompt_lower or "hello" in prompt_lower or "hi" in prompt_lower:
            response = "Hello! I'm doing well, thank you for asking. I'm here to help you with any questions or tasks you have."
        else:
            response = f"[Mock Response to: {prompt[:100]}...]"
        
        return LLMResponse(
            content=response,
            model=self._model,
            usage={
                'prompt_tokens': len(prompt.split()),
                'completion_tokens': len(response.split()),
                'total_tokens': len(prompt.split()) + len(response.split())
            }
        )
    
    def generate_with_context(
        self,
        query: str,
        context: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ) -> LLMResponse:
        """Generate mock response with context."""
        if not context:
            return self.generate(query, system_prompt, temperature, max_tokens, **kwargs)
        
        # Use context to provide better answers
        context_text = "\n".join(context)
        query_lower = query.lower()
        
        # Try to extract relevant information from context
        if "gemini" in query_lower:
            # Look for Gemini info in context
            for ctx in context:
                if "gemini" in ctx.lower():
                    response = f"Based on available information: {ctx[:200]}..."
                    break
            else:
                response = "Gemini is Google's AI model family. I don't have specific information about Gemini 3.0 in my current knowledge base."
        elif "news" in query_lower or "today" in query_lower:
            # Look for news/current info in context
            news_contexts = [ctx for ctx in context if any(word in ctx.lower() for word in ['news', 'today', 'latest', 'breaking'])]
            if news_contexts:
                response = f"Here's what I found: {news_contexts[0][:300]}..."
            else:
                response = "I don't have current news information available. Please check a reliable news source."
        else:
            # General context-based response
            relevant_context = context[0] if context else ""
            if len(relevant_context) > 50:
                response = f"Based on the information I have: {relevant_context[:200]}..."
            else:
                response = self.generate(query, system_prompt, temperature, max_tokens, **kwargs).content
        
        return LLMResponse(
            content=response,
            model=self._model,
            usage={
                'prompt_tokens': len(query.split()) + sum(len(c.split()) for c in context),
                'completion_tokens': len(response.split()),
                'total_tokens': len(query.split()) + len(response.split())
            }
        )


def create_llm(
    provider: str = "openai",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs
) -> BaseLLM:
    """
    Factory function to create LLM instances.
    
    Args:
        provider: LLM provider ("openai", "anthropic", "mock")
        model: Optional model override
        api_key: Optional API key
        **kwargs: Additional provider-specific arguments
        
    Returns:
        BaseLLM instance
    """
    if provider == "openai":
        return OpenAILLM(
            model=model or "gpt-4o-mini",
            api_key=api_key,
            **kwargs
        )
    elif provider == "anthropic":
        return AnthropicLLM(
            model=model or "claude-sonnet-4-20250514",
            api_key=api_key,
            **kwargs
        )
    elif provider == "mock":
        return MockLLM(model=model or "mock-model")
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")

