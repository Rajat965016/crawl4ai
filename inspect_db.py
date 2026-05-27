import chromadb

def inspect_db():
    persist_directory = "./chroma_db"
    collection_name = "rag_documents"
    
    print(f"🗄️ Connecting to persistent ChromaDB at: {persist_directory}...")
    client = chromadb.PersistentClient(path=persist_directory)
    
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as e:
        print(f"❌ Collection '{collection_name}' not found. Error: {e}")
        return
        
    # 1. Total number of stored chunks
    count = collection.count()
    print(f"\n📊 (1) Total number of stored chunks: {count}")
    
    if count == 0:
        print("Empty collection.")
        return

    # 2. Get a sample of 3 records
    print("\n🔍 (2) Sample of 3 records in collection:")
    results = collection.get(limit=min(3, count))
    
    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])
    
    for idx, (doc, meta) in enumerate(zip(documents, metadatas), 1):
        url = meta.get("source_url", "") or meta.get("url", "No URL")
        chunk_idx = meta.get("chunk_index", "N/A")
        print(f"[{idx}] Source URL: {url} | Chunk Index: {chunk_idx}")
        print(f"    Text: {doc[:200].strip()}...")
        print("-" * 50)
        
    # 3. Get unique source_url values
    print("\n🌐 (3) Unique source_urls stored in the collection:")
    all_results = collection.get(include=["metadatas"], limit=count)
    all_metadatas = all_results.get("metadatas", [])
    
    unique_urls = set()
    for meta in all_metadatas:
        url = meta.get("source_url", "") or meta.get("url", "")
        if url:
            unique_urls.add(url)
            
    for url in sorted(unique_urls):
        print(f"  - {url}")

if __name__ == "__main__":
    inspect_db()
