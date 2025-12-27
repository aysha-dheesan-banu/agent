"""
Lifelong Intelligence AI - Streamlit Application
==================================================

Ready-to-use chat interface with memory-augmented AI.
Just open and start chatting - no configuration needed!
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from agent.reasoning_agent import ReasoningAgent, AgentResponse
from evaluation.metrics import EvaluationMetrics

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Lifelong Intelligence AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =============================================================================
# Custom CSS
# =============================================================================

st.markdown("""
<style>
    /* Dark theme */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, sans-serif;
        background: linear-gradient(90deg, #00d4ff, #7b68ee, #ff6b9d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* Chat container */
    .chat-message {
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        animation: fadeIn 0.3s ease;
    }
    
    .user-msg {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.15), rgba(0, 212, 255, 0.05));
        border-left: 4px solid #00d4ff;
    }
    
    .ai-msg {
        background: linear-gradient(135deg, rgba(123, 104, 238, 0.15), rgba(123, 104, 238, 0.05));
        border-left: 4px solid #7b68ee;
    }
    
    /* Memory badge */
    .memory-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 2px;
        background: rgba(255, 107, 157, 0.2);
        border: 1px solid #ff6b9d;
        color: #ff6b9d;
    }
    
    /* Stats card */
    .stat-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: bold;
        color: #00d4ff;
    }
    
    .stat-label {
        color: #888;
        font-size: 0.8rem;
    }
    
    /* Feedback buttons */
    .stButton > button {
        border-radius: 20px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =============================================================================
# Auto-Initialize Agent
# =============================================================================

@st.cache_resource
def get_agent():
    """Initialize the agent once and cache it."""
    persist_dir = Path(__file__).parent / "memory_data"
    
    # Try to use OpenAI if API key is available, otherwise use mock
    api_key = os.getenv("OPENAI_API_KEY")
    
    if api_key:
        provider = "openai"
        model = "gpt-4o-mini"
    else:
        # Use mock but warn user
        provider = "mock"
        model = None
        st.warning("⚠️ No OpenAI API key found. Using mock responses. Set OPENAI_API_KEY environment variable for real AI responses.")
    
    agent = ReasoningAgent(
        llm_provider=provider,
        llm_model=model,
        embedding_provider="local",
        persist_dir=str(persist_dir),
        vector_top_k=5,
        synaptic_top_k=5,
        auto_save=True
    )
    
    return agent

# Initialize on load
agent = get_agent()

# =============================================================================
# Session State
# =============================================================================

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'last_response' not in st.session_state:
    st.session_state.last_response = None

if 'metrics' not in st.session_state:
    st.session_state.metrics = EvaluationMetrics()

# =============================================================================
# Main Chat Interface
# =============================================================================

# Header
st.markdown("# 🧠 Lifelong Intelligence AI")
st.markdown("*I learn and remember from every conversation*")

# Stats bar
col1, col2, col3, col4, col5 = st.columns(5)
stats = agent.get_memory_stats()

with col1:
    st.metric("💭 Memories", stats['synaptic_memory']['total_memories'])
with col2:
    st.metric("📚 Knowledge", stats['vector_memory']['total_documents'])
with col3:
    st.metric("💬 Chats", stats['agent_stats']['total_queries'])
with col4:
    st.metric("🌐 Web Searches", stats['agent_stats'].get('web_searches', 0))
with col5:
    hit_rate = (stats['agent_stats']['memory_hits'] / max(stats['agent_stats']['total_queries'], 1)) * 100
    st.metric("🎯 Memory Use", f"{hit_rate:.0f}%")

st.markdown("---")

# Chat history display
chat_container = st.container()

with chat_container:
    for msg in st.session_state.messages:
        if msg['role'] == 'user':
            st.markdown(f"""
            <div class="chat-message user-msg">
                <strong>👤 You:</strong><br>{msg['content']}
            </div>
            """, unsafe_allow_html=True)
        else:
            memories_used = msg.get('memories_used', 0)
            memory_info = f"<span class='memory-badge'>📚 {memories_used} memories used</span>" if memories_used > 0 else ""
            
            st.markdown(f"""
            <div class="chat-message ai-msg">
                <strong>🧠 AI:</strong> {memory_info}<br><br>{msg['content']}
            </div>
            """, unsafe_allow_html=True)

# Feedback section (if there's a last response)
if st.session_state.last_response and len(st.session_state.messages) > 0:
    st.markdown("**Was this helpful?**")
    fcol1, fcol2, fcol3, fcol4 = st.columns([1, 1, 1, 4])
    
    with fcol1:
        if st.button("✅ Yes"):
            agent.handle_feedback(st.session_state.last_response.interaction_id, "correct")
            st.toast("Thanks! I'll remember this worked well.", icon="✅")
    
    with fcol2:
        if st.button("❌ No"):
            agent.handle_feedback(st.session_state.last_response.interaction_id, "incorrect")
            st.toast("Got it, I'll learn from this.", icon="📝")
    
    with fcol3:
        if st.button("⭐ Important"):
            agent.handle_feedback(st.session_state.last_response.interaction_id, "critical")
            st.toast("Marked as important knowledge!", icon="⭐")

st.markdown("---")

# Input area
user_input = st.chat_input("Ask me anything... I learn from every conversation!")

if user_input:
    # Add user message
    st.session_state.messages.append({
        'role': 'user',
        'content': user_input
    })
    
    # Process with agent
    import time
    start = time.time()
    response = agent.process_query(user_input)
    elapsed = (time.time() - start) * 1000
    
    # Track metrics
    st.session_state.metrics.improvement.record_query(
        query=user_input,
        response=response.answer,
        memory_used=response.memory_enabled,
        memories_retrieved=len(response.memory_influences),
        response_time_ms=elapsed
    )
    
    # Store response
    st.session_state.last_response = response
    
    # Add AI message
    st.session_state.messages.append({
        'role': 'assistant',
        'content': response.answer,
        'memories_used': len(response.memory_influences),
        'interaction_id': response.interaction_id
    })
    
    # Rerun to show new messages
    st.rerun()

# =============================================================================
# Sidebar - Memory Explorer
# =============================================================================

with st.sidebar:
    st.markdown("## 🧠 Memory Explorer")
    
    # Memory toggle
    memory_on = st.toggle("Memory System", value=agent.memory_enabled, help="Enable/disable memory retrieval")
    if memory_on != agent.memory_enabled:
        agent.toggle_memory(memory_on)
        st.toast(f"Memory {'enabled' if memory_on else 'disabled'}")
    
    # Web search toggle
    web_on = st.toggle("🌐 Web Search", value=agent.web_search_enabled, help="Search the web for current information")
    if web_on != agent.web_search_enabled:
        agent.web_search_enabled = web_on
        st.toast(f"Web search {'enabled' if web_on else 'disabled'}")
    
    st.markdown("---")
    
    # Top memories
    st.markdown("### 📊 Top Memories")
    top_mems = agent.get_top_memories(n=5, memory_type="synaptic")
    
    if top_mems:
        for mem in top_mems:
            importance = mem['importance']
            color = "#6bcb77" if importance > 0.7 else "#ffd93d" if importance > 0.4 else "#ff6b6b"
            
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.05); padding: 10px; border-radius: 8px; margin: 5px 0; border-left: 3px solid {color};">
                <small style="color: {color};">●</small> <strong>{importance:.0%}</strong><br>
                <small style="color: #888;">{mem['content'][:80]}...</small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No memories yet. Start chatting!")
    
    st.markdown("---")
    
    # Actions
    st.markdown("### ⚡ Actions")
    
    if st.button("🔄 Apply Memory Decay", use_container_width=True):
        result = agent.apply_decay()
        st.success(f"Decayed {result['memories_decayed']} memories")
    
    if st.button("🧹 Prune Weak Memories", use_container_width=True):
        pruned = agent.prune_memories()
        st.success(f"Pruned {pruned} memories")
    
    st.markdown("---")
    
    # Web search
    st.markdown("### 🌐 Search Web")
    search_query = st.text_input("Search for:", placeholder="Latest news, events...")
    if st.button("🔍 Search Now", use_container_width=True):
        if search_query.strip():
            with st.spinner("Searching..."):
                results = agent.search_web(search_query)
                st.markdown(results)
        else:
            st.warning("Enter a search query")
    
    st.markdown("---")
    
    # Add knowledge
    st.markdown("### 📚 Add Knowledge")
    new_knowledge = st.text_area("Teach me something:", height=100, placeholder="Enter facts or information...")
    if st.button("💾 Save Knowledge", use_container_width=True):
        if new_knowledge.strip():
            doc_id = agent.add_knowledge(new_knowledge)
            st.success(f"Learned! ID: {doc_id[:8]}...")
        else:
            st.warning("Please enter some text")
    
    st.markdown("---")
    
    # Danger zone
    with st.expander("⚠️ Danger Zone"):
        if st.button("🗑️ Clear All Memory", type="secondary", use_container_width=True):
            agent.clear_all()
            st.session_state.messages = []
            st.session_state.last_response = None
            st.warning("Memory cleared!")
            st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    🧠 <strong>Lifelong Intelligence AI</strong> - Learning without retraining<br>
    <em>Every conversation makes me wiser</em>
</div>
""", unsafe_allow_html=True)
