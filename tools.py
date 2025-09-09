# tools.py
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

def should_use_web_search(query: str) -> bool:
    """Decide if user input should trigger a web search"""
    keywords = ["news", "latest", "current", "today", "price", "weather"]
    return any(word in query.lower() for word in keywords)

def search_duckduckgo(query: str):
    """Search DuckDuckGo and return (snippet, url)"""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=1))
    if results:
        return results[0]["body"], results[0]["href"]
    return "No results", None

def scrape_webpage(url: str) -> str:
    """Scrape plain text from a webpage"""
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
        if response.status_code != 200:
            return "Failed to retrieve content"
        soup = BeautifulSoup(response.text, "html.parser")
        return soup.get_text()[:2000]  # limit to avoid huge dumps
    except Exception as e:
        return f"Scraping error: {e}"
