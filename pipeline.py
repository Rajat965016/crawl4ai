import sys
import os
import asyncio
import argparse

# Ensure the root dir is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline.search import search
from rag_pipeline.crawler import crawl
from rag_pipeline.vector_store import store, query, COLLECTION_NAME, chunk_text

async def run_pipeline(query_text: str):
    print(f"🚀 Starting RAG Ingestion Pipeline for: '{query_text}'...")
    
    # 1. Search Stage
    print("\n🔍 Stage 1: Searching SearXNG...")
    search_results = await search(query_text, max_results=3)
    urls = [res["url"] for res in search_results]
    print(f"🔗 Found {len(urls)} target URLs to scrape:")
    for url in urls:
        print(f"  - {url}")
        
    if not urls:
        print("❌ No URLs found. Exiting.")
        return

    # 2. Crawl Stage
    print("\n🕷️ Stage 2: Crawling web pages concurrently...")
    crawled_docs = await crawl(urls)
    print(f"📄 Successfully crawled {len(crawled_docs)} out of {len(urls)} pages.")
    
    if not crawled_docs:
        print("❌ No pages crawled successfully. Exiting.")
        return

    # 3. Store Stage
    print("\n💾 Stage 3: Storing vectors and texts in local ChromaDB...")
    # Calculate how many chunks will be stored
    total_chunks = sum(len(chunk_text(doc.get("markdown", ""))) for doc in crawled_docs)
    
    store(crawled_docs)
    print(f"✨ Successfully stored {total_chunks} chunks in collection '{COLLECTION_NAME}'.")
    
    # 4. Retrieval Test Stage
    test_q = f"Summarize key aspects of: {query_text}"
    print(f"\n🔍 Stage 4: Quick Retrieval Test for: '{test_q}'")
    matches = query(test_q, k=2)
    
    print("📚 === TOP 2 RETRIEVED SEMANTIC CONTEXTS ===")
    for idx, match in enumerate(matches, 1):
        print(f"\n[{idx}] Source URL: {match['source_url']}")
        print(f"    Distance:   {match['distance']:.4f}")
        print(f"    Text:       {match['text'][:200]}...")
        print("-" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Ingestion Pipeline CLI")
    parser.add_argument("query", type=str, nargs="?", default="Crawl4AI python async web crawler", help="The query to search and ingest")
    args = parser.parse_args()
    
    asyncio.run(run_pipeline(args.query))
