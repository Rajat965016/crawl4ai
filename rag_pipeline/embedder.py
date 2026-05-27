from typing import List
from sentence_transformers import SentenceTransformer

class LocalEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the local SentenceTransformer model.
        Forces downloading or loads from local cache.
        """
        print(f"🤗 Loading local embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generates 384-dimensional embeddings for a list of chunk texts.
        Returns a list of float vectors.
        """
        if not texts:
            return []
            
        embeddings = self.model.encode(texts, show_progress_bar=False)
        # Convert numpy arrays to standard python lists of floats
        return [vector.tolist() for vector in embeddings]
