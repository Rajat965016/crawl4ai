import os
import asyncio
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from groq import AsyncGroq
from openai import AsyncOpenAI

# Load environment variables
load_dotenv()

# Select LLM Provider and initialize corresponding client
llm_provider = os.environ.get("LLM_PROVIDER", "").strip().lower() or "groq"
openai_model = os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"

client = None
if llm_provider == "openai":
    print(f"🤖 Active LLM Provider: OPENAI | Model: {openai_model}")
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=openai_api_key)
else:
    print(f"🤖 Active LLM Provider: GROQ | Model: llama-3.3-70b-versatile")
    groq_api_key = os.environ.get("GROQ_API_KEY")
    client = AsyncGroq(api_key=groq_api_key)


# Import pipeline components
from rag_pipeline.search import search as async_search
from rag_pipeline.crawler import (
    crawl as async_crawl,
    deep_crawl as async_deep_crawl,
)
from rag_pipeline.vector_store import (
    store as store_docs,
    query as query_vectors,
    chunk_text,
    COLLECTION_NAME,
)

app = FastAPI(title="RAG Pipeline API", version="0.1.0")


# Enable CORS for the Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def generate_llm_response(system_prompt: str, user_prompt: str) -> str:
    """
    Helper function to select the active provider (Groq or OpenAI) and generate a response.
    """
    if llm_provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not configured on the server.")
        try:
            completion = await client.chat.completions.create(
                model=openai_model,

                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=200,
            )
            return completion.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Error calling OpenAI API: {str(e)}")
    else:
        # Default Groq path
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not configured on the server.")
        try:
            completion = await client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=200,
            )
            return completion.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Error calling Groq API: {str(e)}")




@app.get("/query")
async def get_query(
    q: str = Query(..., description="Search query"),
    k: int = Query(5, description="Number of top results"),
) -> Dict[str, Any]:
    """Retrieve top‑k chunks from the existing ChromaDB collection.
    This endpoint does **not** trigger crawling; it only reads the vector store.
    """
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required.")
    results: List[Dict[str, Any]] = query_vectors(q, k=k)
    return {"results": results}

@app.get("/ingest")
async def get_ingest(
    q: str = Query(..., description="Search query to ingest")
) -> Dict[str, Any]:
    """Run the full RAG pipeline for the supplied query.

    Steps performed:
    1️⃣ Search SearXNG → URLs
    2️⃣ Crawl URLs concurrently → markdown content
    3️⃣ Chunk, embed and store in ChromaDB
    Returns a JSON summary of the operation.
    """
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required.")

    # 1️⃣ Search stage
    search_results = await async_search(q, max_results=5)
    urls: List[str] = [item["url"] for item in search_results]

    # 2️⃣ Crawl stage
    crawled_docs = await async_crawl(urls)

    # 3️⃣ Store stage – calculate how many chunks will be stored
    total_chunks = sum(len(chunk_text(doc.get("markdown", ""))) for doc in crawled_docs)
    store_docs(crawled_docs)

    summary = {
        "query": q,
        "urls_found": len(urls),
        "pages_crawled": len(crawled_docs),
        "chunks_stored": total_chunks,
        "collection_name": COLLECTION_NAME,
    }
    return summary

@app.get("/ingest_url")
async def ingest_url(
    url: str = Query(..., description="Exact URL to ingest")
) -> Dict[str, Any]:
    """Crawl a single provided URL, chunk/embed/store, and return a summary.
    This endpoint bypasses the SearXNG search step.
    """
    if not url:
        raise HTTPException(status_code=400, detail="URL parameter 'url' is required.")
    # Crawl the single URL
    crawled_docs = await async_crawl([url])
    # Compute stored chunks
    total_chunks = sum(len(chunk_text(doc.get("markdown", ""))) for doc in crawled_docs)
    store_docs(crawled_docs)
    summary = {
        "url": url,
        "pages_crawled": len(crawled_docs),
        "chunks_stored": total_chunks,
        "collection_name": COLLECTION_NAME,
    }
    return summary

@app.get("/ingest_site")
async def ingest_site(
    url: str = Query(..., description="The seed URL of the site to crawl"),
    max_depth: int = Query(2, description="Maximum depth of the BFS crawl"),
    max_pages: int = Query(50, description="Maximum number of pages to crawl")
) -> Dict[str, Any]:
    """Perform a deep recursive site crawl using BFSDeepCrawlStrategy, chunk/embed/store, and return a summary."""
    if not url:
        raise HTTPException(status_code=400, detail="URL parameter 'url' is required.")

    try:
        crawled_docs = await async_deep_crawl(url, max_depth=max_depth, max_pages=max_pages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Deep crawl failed: {str(e)}")

    if not crawled_docs:
        return {
            "start_url": url,
            "pages_crawled": 0,
            "chunks_stored": 0,
            "collection_name": COLLECTION_NAME,
            "message": "No pages crawled successfully."
        }

    # Store stage – calculate how many chunks will be stored
    total_chunks = sum(len(chunk_text(doc.get("markdown", ""))) for doc in crawled_docs)
    
    try:
        store_docs(crawled_docs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store documents: {str(e)}")

    summary = {
        "start_url": url,
        "pages_crawled": len(crawled_docs),
        "chunks_stored": total_chunks,
        "collection_name": COLLECTION_NAME,
    }
    return summary

@app.get("/ask")
async def ask_endpoint(
    q: str = Query(..., description="The user's question to be answered"),
    k: int = Query(5, description="Number of top chunks to retrieve from the vector store")
) -> Dict[str, Any]:
    """Retrieve top‑k chunks from ChromaDB and generate an answer using Groq LLM (llama-3.3-70b-versatile)."""
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required.")

    # 1. Retrieve top‑k chunks from ChromaDB by reusing the existing query_vectors function
    try:
        results: List[Dict[str, Any]] = query_vectors(q, k=k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying vector store: {str(e)}")

    # 2. Build a context string from those chunks and compile unique source_url values
    context_chunks = []
    unique_sources = set()
    for idx, chunk in enumerate(results):
        text = chunk.get("text", "")
        source_url = chunk.get("source_url", "")
        
        if text:
            context_chunks.append(f"Context chunk {idx+1}:\n{text}")
        if source_url:
            unique_sources.add(source_url)

    context_str = "\n\n".join(context_chunks)

    # 3. Call the active LLM provider (Groq or OpenAI)
    system_prompt = (
        "You are a friendly, helpful assistant answering questions on behalf of the company using the provided context.\n"
        "Instructions:\n"
        "1. Treat the provided context as the source of truth. You may summarize, rephrase, and make reasonable, "
        "practical connections within the context to be helpful (for example, if the context describes mobile app "
        "development services, you can naturally apply that to answer a question about building a mobile game).\n"
        "2. Do NOT introduce specific facts, figures, names, prices, or recommendations that are not supported by the context. Do not invent any outside details.\n"
        "3. Only state that the information isn't available when the context contains absolutely nothing relevant "
        "to the question. Do not refuse merely because the exact wording differs or it does not address every sub-part of the question.\n"
        "4. Keep your answers warm, natural, and concise (2 to 4 sentences max). Do NOT include any introductory filler preamble (such as 'Based on the provided context...'). Just output the answer directly."
    )


    user_prompt = f"Context:\n{context_str}\n\nQuestion: {q}"

    try:
        answer = await generate_llm_response(system_prompt, user_prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    # 4. Return JSON
    return {
        "answer": answer,
        "sources": sorted(list(unique_sources))
    }
