"""
Web Search Module for Real-Time Information
============================================

Enables the AI to search the web for current information,
news, and updates about anything happening in the world.
"""

import os
import json
import logging
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    snippet: str
    url: str
    source: str = ""
    
    def to_text(self) -> str:
        return f"**{self.title}**\n{self.snippet}\nSource: {self.url}"


class WebSearchEngine:
    """
    Web search engine for fetching real-time information.
    
    Supports multiple backends:
    - DuckDuckGo (free, no API key)
    - Google Custom Search (requires API key)
    - Tavily (AI-optimized search)
    """
    
    def __init__(
        self,
        backend: str = "duckduckgo",
        api_key: Optional[str] = None
    ):
        self.backend = backend
        self.api_key = api_key or os.getenv("SEARCH_API_KEY")
        logger.info(f"WebSearchEngine initialized with backend: {backend}")
    
    def search(
        self,
        query: str,
        num_results: int = 5,
        region: str = "wt-wt"
    ) -> List[SearchResult]:
        """
        Search the web for information.
        
        Args:
            query: Search query
            num_results: Number of results to return
            region: Region for results (wt-wt = worldwide)
            
        Returns:
            List of SearchResult objects
        """
        if self.backend == "duckduckgo":
            return self._search_duckduckgo(query, num_results)
        elif self.backend == "google":
            return self._search_google(query, num_results)
        elif self.backend == "tavily":
            return self._search_tavily(query, num_results)
        else:
            return self._search_duckduckgo(query, num_results)
    
    def _search_duckduckgo(
        self,
        query: str,
        num_results: int = 5
    ) -> List[SearchResult]:
        """Search using DuckDuckGo (free, no API key needed)."""
        try:
            from duckduckgo_search import DDGS
            
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=num_results):
                    results.append(SearchResult(
                        title=r.get('title', ''),
                        snippet=r.get('body', ''),
                        url=r.get('href', ''),
                        source="DuckDuckGo"
                    ))
            
            logger.info(f"DuckDuckGo search: {len(results)} results for '{query}'")
            return results
            
        except ImportError:
            logger.warning("duckduckgo-search not installed, using fallback")
            return self._search_fallback(query, num_results)
        except Exception as e:
            logger.error(f"DuckDuckGo search error: {e}")
            return self._search_fallback(query, num_results)
    
    def _search_google(
        self,
        query: str,
        num_results: int = 5
    ) -> List[SearchResult]:
        """Search using Google Custom Search API."""
        if not self.api_key:
            logger.warning("No Google API key, falling back to DuckDuckGo")
            return self._search_duckduckgo(query, num_results)
        
        try:
            cx = os.getenv("GOOGLE_SEARCH_CX", "")
            url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "key": self.api_key,
                "cx": cx,
                "q": query,
                "num": num_results
            }
            
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            results = []
            for item in data.get("items", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    url=item.get("link", ""),
                    source="Google"
                ))
            
            return results
            
        except Exception as e:
            logger.error(f"Google search error: {e}")
            return self._search_duckduckgo(query, num_results)
    
    def _search_tavily(
        self,
        query: str,
        num_results: int = 5
    ) -> List[SearchResult]:
        """Search using Tavily AI Search API."""
        api_key = self.api_key or os.getenv("TAVILY_API_KEY")
        
        if not api_key:
            return self._search_duckduckgo(query, num_results)
        
        try:
            url = "https://api.tavily.com/search"
            payload = {
                "api_key": api_key,
                "query": query,
                "max_results": num_results,
                "include_answer": True
            }
            
            response = requests.post(url, json=payload, timeout=15)
            data = response.json()
            
            results = []
            for item in data.get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    url=item.get("url", ""),
                    source="Tavily"
                ))
            
            return results
            
        except Exception as e:
            logger.error(f"Tavily search error: {e}")
            return self._search_duckduckgo(query, num_results)
    
    def _search_fallback(
        self,
        query: str,
        num_results: int = 5
    ) -> List[SearchResult]:
        """Fallback search using simple HTTP request."""
        try:
            # Use a simple web scraping approach
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            
            # Try to get some basic info
            url = f"https://api.duckduckgo.com/?q={query}&format=json"
            response = requests.get(url, headers=headers, timeout=10)
            data = response.json()
            
            results = []
            
            # Get abstract if available
            if data.get("Abstract"):
                results.append(SearchResult(
                    title=data.get("Heading", query),
                    snippet=data.get("Abstract", ""),
                    url=data.get("AbstractURL", ""),
                    source="DuckDuckGo Instant"
                ))
            
            # Get related topics
            for topic in data.get("RelatedTopics", [])[:num_results]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(SearchResult(
                        title=topic.get("Text", "")[:50] + "...",
                        snippet=topic.get("Text", ""),
                        url=topic.get("FirstURL", ""),
                        source="DuckDuckGo"
                    ))
            
            return results[:num_results]
            
        except Exception as e:
            logger.error(f"Fallback search error: {e}")
            return []
    
    def get_news(
        self,
        topic: str = "world",
        num_results: int = 5
    ) -> List[SearchResult]:
        """Get latest news on a topic."""
        query = f"{topic} latest news today {datetime.now().strftime('%Y')}"
        return self.search(query, num_results)
    
    def search_and_summarize(
        self,
        query: str,
        num_results: int = 3
    ) -> str:
        """Search and return a formatted summary."""
        results = self.search(query, num_results)
        
        if not results:
            return f"No results found for: {query}"
        
        lines = [f"## Search Results for: {query}\n"]
        lines.append(f"*Retrieved: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")
        
        for i, r in enumerate(results, 1):
            lines.append(f"### {i}. {r.title}")
            lines.append(f"{r.snippet}")
            lines.append(f"*Source: {r.url}*\n")
        
        return "\n".join(lines)

