#!/usr/bin/env python3
"""
Quick Test for Improved Responses
=================================
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from agent.reasoning_agent import ReasoningAgent

def test_improved_responses():
    print("Testing Improved Response System")
    print("=" * 40)
    
    agent = ReasoningAgent(llm_provider="mock", persist_dir="./memory_data")
    
    # Test 1: Gemini query (should trigger web search)
    print("1. Testing Gemini Query:")
    response1 = agent.process_query("What is Gemini 3.0?")
    print(f"   Answer: {response1.answer[:100]}...")
    print(f"   Memory influences: {len(response1.memory_influences)}")
    print(f"   Web search triggered: {any(m.memory_type == 'web' for m in response1.memory_influences)}")
    
    # Test 2: News query (should trigger web search)
    print("\n2. Testing News Query:")
    response2 = agent.process_query("What is today's news?")
    print(f"   Answer: {response2.answer[:100]}...")
    print(f"   Memory influences: {len(response2.memory_influences)}")
    print(f"   Web search triggered: {any(m.memory_type == 'web' for m in response2.memory_influences)}")
    
    # Test 3: General query (should use memory)
    print("\n3. Testing General Query:")
    response3 = agent.process_query("Hello, how are you?")
    print(f"   Answer: {response3.answer[:100]}...")
    print(f"   Memory influences: {len(response3.memory_influences)}")
    
    print("\n" + "=" * 40)
    print("Test completed successfully!")
    
    # Show memory stats
    stats = agent.get_memory_stats()
    print(f"Total web searches: {stats['agent_stats']['web_searches']}")
    print(f"Total memories: {stats['synaptic_memory']['total_memories']}")

if __name__ == "__main__":
    test_improved_responses()