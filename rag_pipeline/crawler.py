import asyncio
from typing import List, Dict, Any
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy


async def crawl(urls: List[str]) -> List[Dict[str, str]]:
    """
    Scrapes multiple URLs concurrently using AsyncWebCrawler.arun_many().
    Uses a DefaultMarkdownGenerator with PruningContentFilter and CacheMode.BYPASS.
    Returns a list of dicts with keys: 'url', 'markdown' (pruned fit_markdown).
    Only successful crawl results are returned.
    """
    if not urls:
        return []
        
    browser_config = BrowserConfig(
        headless=True,
        verbose=False
    )
    
    run_config = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter()
        ),
        cache_mode=CacheMode.BYPASS
    )
    
    scraped_docs = []
    
    async with AsyncWebCrawler(config=browser_config) as crawler:
        print(f"🕸️ Crawling {len(urls)} URLs concurrently using arun_many()...")
        results = await crawler.arun_many(
            urls=urls,
            config=run_config
        )
        
        for res in results:
            if res.success:
                clean_markdown = ""
                if res.markdown and res.markdown.fit_markdown:
                    clean_markdown = res.markdown.fit_markdown
                elif res.markdown and res.markdown.raw_markdown:
                    clean_markdown = res.markdown.raw_markdown
                    
                scraped_docs.append({
                    "url": res.url,
                    "markdown": clean_markdown.strip()
                })
            else:
                print(f"⚠️ Scraping failed for {res.url}: {res.error_message}")
                
    return scraped_docs

async def deep_crawl(start_url: str, max_depth: int = 2, max_pages: int = 50) -> List[Dict[str, str]]:
    """
    Crawls a site deeply starting from a seed URL using BFSDeepCrawlStrategy.
    Stays on the same domain only (include_external=False).
    Returns a list of dicts with keys: 'url', 'markdown'.
    """
    if not start_url:
        return []
        
    browser_config = BrowserConfig(
        headless=True,
        verbose=False
    )
    
    deep_strategy = BFSDeepCrawlStrategy(
        max_depth=max_depth,
        max_pages=max_pages,
        include_external=False
    )
    
    run_config = CrawlerRunConfig(
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=PruningContentFilter()
        ),
        cache_mode=CacheMode.BYPASS,
        deep_crawl_strategy=deep_strategy
    )
    
    scraped_docs = []
    
    async with AsyncWebCrawler(config=browser_config) as crawler:
        print(f"🕸️ Running BFS Deep Crawl on {start_url} (max_depth={max_depth}, max_pages={max_pages})...")
        results = await crawler.arun(
            url=start_url,
            config=run_config
        )
        
        # In Crawl4AI, when deep_crawl_strategy is passed to arun, it returns a list of results.
        # Just in case it's a single result, wrap it.
        if not isinstance(results, list):
            results = [results]
            
        seen_urls = set()
        for res in results:
            if res.success:
                # Normalize URL to avoid duplicates like trailing slashes or casing differences
                normalized_url = res.url.strip().lower().rstrip('/')
                if normalized_url in seen_urls:
                    continue
                seen_urls.add(normalized_url)
                
                clean_markdown = ""
                if res.markdown and res.markdown.fit_markdown:
                    clean_markdown = res.markdown.fit_markdown
                elif res.markdown and res.markdown.raw_markdown:
                    clean_markdown = res.markdown.raw_markdown
                    
                scraped_docs.append({
                    "url": res.url,
                    "markdown": clean_markdown.strip()
                })
            else:
                print(f"⚠️ Deep scrap failure for URL {res.url}: {res.error_message}")
                
    return scraped_docs

class WebCrawlerStage:

    def __init__(self, browser_config: BrowserConfig = None, run_config: CrawlerRunConfig = None):
        """
        Backward-compatible wrapper stage for the RAG ingestion pipeline.
        """
        self.browser_config = browser_config
        self.run_config = run_config

    async def crawl_urls(self, urls: List[str]) -> List[Dict[str, str]]:
        docs = await crawl(urls)
        # Add empty title for compat with chunker
        for doc in docs:
            doc["title"] = ""
        return docs

if __name__ == "__main__":
    async def test():
        print("🕸️ Testing Crawler stage in isolation...")
        test_urls = [
            "https://docs.crawl4ai.com/",
            "https://docs.crawl4ai.com/core/quickstart/"
        ]
        results = await crawl(test_urls)
        print(f"✨ Successfully crawled {len(results)} out of {len(test_urls)} pages.\n")
        for idx, res in enumerate(results, 1):
            print(f"[{idx}] URL: {res['url']}")
            print(f"    Clean markdown length: {len(res['markdown'])} characters")
            print(f"    Sample: {res['markdown'][:150]}...")
            print("-" * 60)

    asyncio.run(test())
