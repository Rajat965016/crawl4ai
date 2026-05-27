import httpx
import asyncio
from typing import List, Dict, Any

async def search(query: str, max_results: int = 5, base_url: str = "http://localhost:8080") -> List[Dict[str, str]]:
    """
    Sends a query to local SearXNG with format=json.
    Returns a list of dicts containing 'url', 'title', and 'snippet'.
    """
    url = f"{base_url.rstrip('/')}/search"
    params = {
        "q": query,
        "format": "json"
    }
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            results = data.get("results", [])
            parsed_results = []
            for item in results:
                href = item.get("url")
                if href:
                    parsed_results.append({
                        "url": href,
                        "title": item.get("title", ""),
                        "snippet": item.get("content", "") or item.get("snippet", "")
                    })
                if len(parsed_results) >= max_results:
                    break
            return parsed_results
    except Exception as e:
        print(f"❌ Error querying SearXNG: {e}")
        return []

class SearXNGClient:
    def __init__(self, base_url: str = "http://localhost:8080"):
        self.base_url = base_url

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        return await search(query, max_results=max_results, base_url=self.base_url)

if __name__ == "__main__":
    async def test():
        print("🔍 Testing SearXNG search in isolation...")
        query = "Crawl4AI python library documentation"
        results = await search(query, max_results=3)
        print(f"✨ Found {len(results)} results for query: '{query}'\n")
        for idx, res in enumerate(results, 1):
            print(f"[{idx}] Title:   {res['title']}")
            print(f"    URL:     {res['url']}")
            print(f"    Snippet: {res['snippet'][:120]}...")
            print("-" * 50)

    asyncio.run(test())
