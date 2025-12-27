#!/usr/bin/env python3
"""
Test Script for Lifelong Intelligence AI
========================================

This script tests the core functionality to ensure everything works properly.
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_basic_functionality():
    """Test basic agent functionality."""
    print("Testing Basic Functionality...")
    
    try:
        from agent.reasoning_agent import ReasoningAgent
        
        # Initialize agent
        agent = ReasoningAgent(
            llm_provider="mock",
            persist_dir="./memory_data"
        )
        
        print("PASS: Agent initialized successfully")
        
        # Test memory stats
        stats = agent.get_memory_stats()
        print(f"PASS: Memory stats: {stats['synaptic_memory']['total_memories']} synaptic, {stats['vector_memory']['total_documents']} vector")
        
        return agent
        
    except Exception as e:
        print(f"FAIL: Basic functionality test failed: {e}")
        return None

def test_knowledge_addition(agent):
    """Test adding knowledge to the system."""
    print("\nTesting Knowledge Addition...")
    
    try:
        # Add some test knowledge
        doc_id = agent.add_knowledge(
            "The capital of France is Paris.",
            category="geography"
        )
        print(f"PASS: Added knowledge with ID: {doc_id}")
        
        # Add an experience
        exp_id = agent.add_experience(
            "Geography questions are common and should be answered accurately.",
            experience_type="insight",
            importance=0.7
        )
        print(f"PASS: Added experience with ID: {exp_id}")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Knowledge addition test failed: {e}")
        return False

def test_query_processing(agent):
    """Test query processing and memory retrieval."""
    print("\nTesting Query Processing...")
    
    try:
        # Test a simple query
        response = agent.process_query("What is the capital of France?")
        print(f"PASS: Query processed successfully")
        print(f"   Answer: {response.answer}")
        print(f"   Memory influences: {len(response.memory_influences)}")
        
        # Test another query
        response2 = agent.process_query("Tell me about geography.")
        print(f"PASS: Second query processed")
        print(f"   Memory influences: {len(response2.memory_influences)}")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Query processing test failed: {e}")
        return False

def test_feedback_system(agent):
    """Test the feedback and learning system."""
    print("\nTesting Feedback System...")
    
    try:
        # Process a query first
        response = agent.process_query("What is machine learning?")
        
        # Provide positive feedback
        feedback_result = agent.handle_feedback(
            response.interaction_id, 
            "correct"
        )
        print(f"PASS: Positive feedback processed: {len(feedback_result['updates'])} memories updated")
        
        # Test critical feedback
        response2 = agent.process_query("This is important information.")
        feedback_result2 = agent.handle_feedback(
            response2.interaction_id,
            "critical"
        )
        print(f"PASS: Critical feedback processed: {len(feedback_result2['updates'])} memories updated")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Feedback system test failed: {e}")
        return False

def test_memory_operations(agent):
    """Test memory operations like decay and pruning."""
    print("\nTesting Memory Operations...")
    
    try:
        # Test memory decay
        decay_result = agent.apply_decay()
        print(f"PASS: Memory decay applied: {decay_result['memories_decayed']} memories affected")
        
        # Test memory pruning (with very low threshold to avoid removing test data)
        pruned = agent.prune_memories(importance_threshold=0.01)
        print(f"PASS: Memory pruning completed: {pruned} memories pruned")
        
        # Get top memories
        top_memories = agent.get_top_memories(n=3)
        print(f"PASS: Retrieved top {len(top_memories)} memories")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Memory operations test failed: {e}")
        return False

def test_web_search(agent):
    """Test web search functionality."""
    print("\nTesting Web Search...")
    
    try:
        # Test web search detection
        needs_search = agent._needs_web_search("What is happening today?")
        print(f"PASS: Web search detection: {'Yes' if needs_search else 'No'} for current events query")
        
        # Test manual web search (might fail without internet)
        try:
            search_result = agent.search_web("Python programming", num_results=2)
            print(f"PASS: Web search executed successfully")
        except Exception as e:
            print(f"WARN: Web search failed (expected if no internet): {e}")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Web search test failed: {e}")
        return False

def test_persistence(agent):
    """Test saving and loading functionality."""
    print("\nTesting Persistence...")
    
    try:
        # Save current state
        agent.save()
        print("PASS: Agent state saved successfully")
        
        # Get current stats
        stats_before = agent.get_memory_stats()
        
        # Create new agent and verify it loads the data
        from agent.reasoning_agent import ReasoningAgent
        new_agent = ReasoningAgent(
            llm_provider="mock",
            persist_dir="./memory_data"
        )
        
        stats_after = new_agent.get_memory_stats()
        
        if (stats_before['synaptic_memory']['total_memories'] == 
            stats_after['synaptic_memory']['total_memories']):
            print("PASS: Memory persistence verified")
            return True
        else:
            print("WARN: Memory counts don't match after reload")
            return False
        
    except Exception as e:
        print(f"FAIL: Persistence test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Lifelong Intelligence AI - System Tests")
    print("=" * 50)
    
    # Test basic functionality
    agent = test_basic_functionality()
    if not agent:
        print("FAIL: Cannot continue tests - basic functionality failed")
        return
    
    # Run all tests
    tests = [
        ("Knowledge Addition", lambda: test_knowledge_addition(agent)),
        ("Query Processing", lambda: test_query_processing(agent)),
        ("Feedback System", lambda: test_feedback_system(agent)),
        ("Memory Operations", lambda: test_memory_operations(agent)),
        ("Web Search", lambda: test_web_search(agent)),
        ("Persistence", lambda: test_persistence(agent))
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"FAIL: {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Results Summary")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("SUCCESS: All tests passed! The system is working correctly.")
    else:
        print("WARNING: Some tests failed. Check the output above for details.")
    
    # Final stats
    final_stats = agent.get_memory_stats()
    print(f"\nFinal Memory State:")
    print(f"  Synaptic Memories: {final_stats['synaptic_memory']['total_memories']}")
    print(f"  Vector Documents: {final_stats['vector_memory']['total_documents']}")
    print(f"  Total Queries: {final_stats['agent_stats']['total_queries']}")

if __name__ == "__main__":
    main()