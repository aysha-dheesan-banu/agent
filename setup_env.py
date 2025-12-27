#!/usr/bin/env python3
"""
Environment Setup Script for Lifelong Intelligence AI
====================================================

This script helps users set up their environment properly for the best experience.
"""

import os
import sys
from pathlib import Path

def check_api_keys():
    """Check for API keys and provide setup instructions."""
    print("🔑 Checking API Keys...")
    
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if openai_key:
        print("✅ OpenAI API key found")
        return True
    elif anthropic_key:
        print("✅ Anthropic API key found")
        return True
    else:
        print("⚠️  No API keys found!")
        print("\nTo get real AI responses instead of mock responses:")
        print("1. Get an API key from OpenAI (https://platform.openai.com/api-keys)")
        print("2. Set it as an environment variable:")
        print("   Windows: set OPENAI_API_KEY=your-key-here")
        print("   Linux/Mac: export OPENAI_API_KEY=your-key-here")
        print("3. Or create a .env file in this directory with:")
        print("   OPENAI_API_KEY=your-key-here")
        return False

def check_dependencies():
    """Check if all required packages are installed."""
    print("\n📦 Checking Dependencies...")
    
    required_packages = [
        "streamlit",
        "openai", 
        "faiss-cpu",
        "sentence-transformers",
        "numpy",
        "pandas",
        "plotly",
        "duckduckgo-search"
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True

def setup_memory_directory():
    """Ensure memory directory exists."""
    print("\n💾 Setting up Memory Directory...")
    
    memory_dir = Path("memory_data")
    memory_dir.mkdir(exist_ok=True)
    (memory_dir / "synaptic").mkdir(exist_ok=True)
    (memory_dir / "vector").mkdir(exist_ok=True)
    
    print("✅ Memory directories created")

def add_sample_knowledge():
    """Add some sample knowledge to get started."""
    print("\n📚 Adding Sample Knowledge...")
    
    try:
        from agent.reasoning_agent import ReasoningAgent
        
        agent = ReasoningAgent(
            llm_provider="mock",  # Use mock for setup
            persist_dir="./memory_data"
        )
        
        # Add some basic knowledge
        sample_knowledge = [
            "Python is a high-level programming language created by Guido van Rossum in 1991.",
            "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
            "The Lifelong Intelligence AI system uses external memory to learn continuously without retraining.",
            "Streamlit is a Python framework for building web applications quickly.",
            "FAISS is a library for efficient similarity search and clustering of dense vectors."
        ]
        
        for i, knowledge in enumerate(sample_knowledge):
            agent.add_knowledge(knowledge, category="fact")
        
        # Add some sample experiences
        agent.add_experience(
            "Users prefer concise, helpful answers over long explanations.",
            experience_type="insight",
            importance=0.8
        )
        
        agent.save()
        print(f"✅ Added {len(sample_knowledge)} knowledge items and 1 experience")
        
    except Exception as e:
        print(f"⚠️  Could not add sample knowledge: {e}")

def main():
    """Main setup function."""
    print("🧠 Lifelong Intelligence AI - Environment Setup")
    print("=" * 50)
    
    # Check dependencies
    deps_ok = check_dependencies()
    
    # Check API keys
    api_ok = check_api_keys()
    
    # Setup directories
    setup_memory_directory()
    
    # Add sample knowledge
    if deps_ok:
        add_sample_knowledge()
    
    print("\n" + "=" * 50)
    print("🚀 Setup Complete!")
    
    if not api_ok:
        print("\n⚠️  IMPORTANT: You're using mock responses.")
        print("Set up an API key for real AI responses.")
    
    print("\nTo start the application:")
    print("streamlit run app.py")
    
    print("\nTo test the system:")
    print("python -c \"from agent.reasoning_agent import ReasoningAgent; agent = ReasoningAgent(); print(agent.process_query('What is Python?').answer)\"")

if __name__ == "__main__":
    main()