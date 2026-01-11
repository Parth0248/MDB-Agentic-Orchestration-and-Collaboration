"""
Web Search Tool - Allows agents to search the internet.

Uses the Brave Search API for web queries.
"""

import os
import requests
from typing import Dict, List, Any

# Brave Search API (Free tier: 2000 queries/month)
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "")
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


def web_search(query: str, count: int = 5) -> List[Dict[str, Any]]:
    """
    Search the web using Brave Search API.
    
    Args:
        query: Search query
        count: Number of results (max 20)
        
    Returns:
        List of search results with title, url, description
    """
    if not BRAVE_API_KEY:
        # Fallback: Return a message that search is unavailable
        return [{
            "title": "Web Search Unavailable",
            "url": "",
            "description": f"No BRAVE_API_KEY configured. Query was: {query}"
        }]
    
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": BRAVE_API_KEY
    }
    
    params = {
        "q": query,
        "count": min(count, 20)
    }
    
    try:
        response = requests.get(BRAVE_SEARCH_URL, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("web", {}).get("results", [])[:count]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "description": item.get("description", "")
            })
        
        return results
        
    except Exception as e:
        return [{
            "title": "Search Error",
            "url": "",
            "description": f"Error: {e}"
        }]


# Tool definition for agent use
web_search_tool = {
    "name": "web_search",
    "description": "Search the internet for information. Use for current events, facts, tutorials, etc.",
    "parameters": {
        "query": {"type": "string", "description": "The search query"},
        "count": {"type": "integer", "description": "Number of results (1-20)", "default": 5}
    },
    "function": web_search
}
