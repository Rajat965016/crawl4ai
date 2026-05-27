import chromadb
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

DB_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

def chunk_text(text: str, chunk_size_words: int = 400, overlap_words: int = 50) -> List[str]:
    """
    Chunks text into ~500-token overlapping chunks.
    Assuming ~4 characters per token or roughly 400 words per chunk.
    """
    words = text.split()
    chunks = []
    if not words:
        return chunks
    
    start = 0
    while start < len(words):
        end = start + chunk_size_words
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += (chunk_size_words - overlap_words)
    return chunks

def store(docs: List[Dict[str, str]]):
    """
    Takes [{url, markdown}], chunks each markdown, embeds, and upserts into ChromaDB.
    """
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    print(f"🤗 Loading embedding model for storing...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    all_ids = []
    all_embeddings = []
    all_documents = []
    all_metadatas = []
    
    for doc in docs:
        url = doc.get("url", "")
        markdown = doc.get("markdown", "")
        if not markdown:
            continue
            
        chunks = chunk_text(markdown)
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{url}_chunk_{idx}"
            # Standard local embedding encoding
            embedding = model.encode(chunk, show_progress_bar=False).tolist()
            
            all_ids.append(chunk_id)
            all_embeddings.append(embedding)
            all_documents.append(chunk)
            all_metadatas.append({
                "source_url": url,
                "chunk_index": idx
            })
            
    if all_ids:
        print(f"📥 Upserting {len(all_ids)} chunks into ChromaDB...")
        collection.upsert(
            ids=all_ids,
            embeddings=all_embeddings,
            documents=all_documents,
            metadatas=all_metadatas
        )
    print("✅ Storing complete.")

def query(text: str, k: int = 3) -> List[Dict[str, Any]]:
    """
    Returns the top-k matching chunks with their source URLs.
    """
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode(text, show_progress_bar=False).tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )
    
    parsed_results = []
    if results and "documents" in results and results["documents"]:
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if "distances" in results else [0.0] * len(documents)
        
        for doc, meta, dist in zip(documents, metadatas, distances):
            parsed_results.append({
                "text": doc,
                "source_url": meta.get("source_url", "") or meta.get("url", ""),
                "distance": dist
            })
            
    return parsed_results

class ChromaVectorStore:
    def __init__(self, persist_directory: str = "./chroma_db", collection_name: str = "rag_documents"):
        """
        Sets up the local embedded persistent client for ChromaDB.
        """
        print(f"🗄️ Initializing ChromaDB persistent client at: {persist_directory} ...")
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(
        self, 
        ids: List[str], 
        documents: List[str], 
        embeddings: List[List[float]], 
        metadatas: List[Dict[str, Any]]
    ) -> None:
        """
        Upserts embeddings, raw chunk texts, and metadata into local ChromaDB.
        """
        if not ids:
            return
            
        print(f"📥 Inserting {len(ids)} chunks into ChromaDB...")
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def query(self, query_embedding: List[float], n_results: int = 3) -> Dict[str, Any]:
        """
        Retrieves the top N most similar chunks based on search query vector.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        return results

if __name__ == "__main__":
    print("🗄️ Testing Store/Query module in isolation...")
    # Seed with dummy document
    test_docs = [{
        "url": "https://example.com/crawl4ai-intro",
        "markdown": "Crawl4AI is an advanced open source library for web scraping. It is designed to be highly LLM-friendly, enabling clean markdown extraction. It supports AsyncWebCrawler with BrowserConfig and CrawlerRunConfig. You can initialize AsyncWebCrawler using standard async context managers."
    }]
    
    store(test_docs)
    
    # Query test
    query_str = "How do we initialize AsyncWebCrawler?"
    print(f"\n🔍 Querying local DB for: '{query_str}'")
    matches = query(query_str, k=1)
    
    for idx, match in enumerate(matches, 1):
        print(f"\n[{idx}] Source URL: {match['source_url']}")
        print(f"    Distance:   {match['distance']:.4f}")
        print(f"    Text snippet: {match['text']}")
