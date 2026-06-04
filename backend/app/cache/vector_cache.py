import os
import hashlib
import chromadb
from app.core.config import settings

class SemanticCache:
    def __init__(self, collection_name="semantic_cache"):
        # Initialize ChromaDB client. Path is configured in .env
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        
        # We use default embeddings from Chroma (all-MiniLM-L6-v2) for caching
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name)
        self.threshold = settings.SEMANTIC_CACHE_THRESHOLD

    def check_cache(self, query: str):
        """
        Check if a highly similar query exists in the cache.
        Returns the cached response if found, else None.
        """
        if self.collection.count() == 0:
            return None
            
        results = self.collection.query(
            query_texts=[query],
            n_results=1,
            include=["documents", "metadatas", "distances"]
        )
        
        if not results['distances'] or not results['distances'][0]:
            return None
            
        distance = results['distances'][0][0]
        
        # ChromaDB default distance is L2. 0.0 is an exact match.
        # We map the similarity threshold (e.g., 0.85) to an acceptable distance (e.g., 1.0 - 0.85 = 0.15).
        # We add a little leeway to make it work reliably.
        acceptable_distance = (1.0 - self.threshold) + 0.2
        
        if distance < acceptable_distance:
            metadata = results['metadatas'][0][0]
            return {
                "response": metadata.get("response", ""),
                "distance": distance,
                "cached": True
            }
        return None

    def set_cache(self, query: str, response: str):
        """
        Store the query and its LLM response in the cache.
        """
        # Generate a unique ID for the document based on the query
        doc_id = hashlib.md5(query.encode()).hexdigest()
        
        # Add or update the document in Chroma
        # We use upsert so if it already exists, it gets updated instead of throwing an error
        self.collection.upsert(
            documents=[query],
            metadatas=[{"response": response}],
            ids=[doc_id]
        )
