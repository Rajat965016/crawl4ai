import chromadb
import sys

def reset_db():
    persist_directory = "./chroma_db"
    collection_name = "rag_documents"
    
    print(f"🗄️ Connecting to persistent ChromaDB at: {persist_directory}...")
    client = chromadb.PersistentClient(path=persist_directory)
    
    try:
        # Check if collection exists
        collection = client.get_collection(name=collection_name)
        count = collection.count()
        print(f"📊 Found collection '{collection_name}' with {count} chunks.")
        
        print(f"🗑️ Deleting collection '{collection_name}'...")
        client.delete_collection(name=collection_name)
        print(f"✅ Reset complete! Successfully removed {count} chunks.")
    except Exception as e:
        # If collection doesn't exist, handle it gracefully
        err_msg = str(e).lower()
        if "does not exist" in err_msg or "not found" in err_msg or "exists" not in err_msg:
            print(f"✅ Collection '{collection_name}' doesn't exist yet. The database is already empty.")
        else:
            print(f"❌ Error resetting database: {e}")
            sys.exit(1)

if __name__ == "__main__":
    reset_db()
