#!/usr/bin/env python3
"""
Demo Script for Lifelong Intelligence AI
========================================

This script demonstrates the key features and improvements made to the system.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

def demo_memory_learning():
    """Demonstrate memory and learning capabilities."""
    print("Lifelong Intelligence AI - Feature Demo")
    print("=" * 50)
    
    from agent.reasoning_agent import ReasoningAgent
    
    # Initialize agent
    agent = ReasoningAgent(
        llm_provider="mock",  # Will show warning if no API key
        persist_dir="./memory_data"
    )
    
    print("1. BASIC QUESTION ANSWERING")
    print("-" * 30)
    
    # Ask about Gemini (should get improved mock response)
    response1 = agent.process_query("What is Gemini 3.0?")
    print(f"Q: What is Gemini 3.0?")
    print(f"A: {response1.answer}")
    print(f"Memory used: {len(response1.memory_influences)} items")
    
    print("\n2. MEMORY STORAGE AND RETRIEVAL")
    print("-" * 30)
    
    # Add some knowledge
    agent.add_knowledge("Gemini is Google's most advanced AI model family, designed for multimodal understanding.")
    agent.add_knowledge("Gemini 3.0 would be the next generation with enhanced reasoning capabilities.")
    
    # Ask again - should now use memory
    response2 = agent.process_query("Tell me about Gemini 3.0")
    print(f"Q: Tell me about Gemini 3.0 (after adding knowledge)")
    print(f"A: {response2.answer}")
    print(f"Memory used: {len(response2.memory_influences)} items")
    
    print("\n3. LEARNING FROM FEEDBACK")
    print("-" * 30)
    
    # Provide positive feedback
    agent.handle_feedback(response2.interaction_id, "correct")
    print("Provided positive feedback - memory importance increased")
    
    # Ask a future-related question
    response3 = agent.process_query("What will happen tomorrow?")
    print(f"Q: What will happen tomorrow?")
    print(f"A: {response3.answer}")
    
    print("\n4. CONVERSATION MEMORY")
    print("-" * 30)
    
    # Show conversation history
    stats = agent.get_memory_stats()
    print(f"Total conversations remembered: {stats['agent_stats']['total_queries']}")
    print(f"Synaptic memories: {stats['synaptic_memory']['total_memories']}")
    print(f"Knowledge documents: {stats['vector_memory']['total_documents']}")
    
    print("\n5. TOP MEMORIES")
    print("-" * 30)
    
    top_memories = agent.get_top_memories(n=3)
    for i, mem in enumerate(top_memories, 1):
        print(f"{i}. Importance: {mem['importance']:.2f} - {mem['content'][:60]}...")
    
    print("\n6. WEB SEARCH CAPABILITY")
    print("-" * 30)
    
    # Test web search detection
    queries_to_test = [
        "What is happening today?",
        "What is Python?",
        "Tell me about tomorrow's weather"
    ]
    
    for query in queries_to_test:
        needs_web = agent._needs_web_search(query)
        print(f"'{query}' -> Web search: {'Yes' if needs_web else 'No'}")
    
    print("\n" + "=" * 50)
    print("DEMO COMPLETE")
    print("=" * 50)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("\nNOTE: You're seeing mock responses because no OpenAI API key is set.")
        print("Set OPENAI_API_KEY environment variable for real AI responses.")
    else:
        print("\nThe system is ready for real AI conversations!")
    
    print("\nKey improvements made:")
    print("- Better mock responses for testing")
    print("- Improved web search detection")
    print("- Enhanced memory retrieval")
    print("- Fixed learning and feedback systems")
    print("- Added comprehensive testing")
    
    return agent

if __name__ == "__main__":
    demo_memory_learning()