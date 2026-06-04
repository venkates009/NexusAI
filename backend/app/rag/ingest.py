import os
import hashlib
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings

class DocumentIngester:
    def __init__(self, collection_name="nexus_docs"):
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.collection_name = collection_name
        # Use simple recursive text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

    @property
    def collection(self):
        return self.chroma_client.get_or_create_collection(name=self.collection_name)

    def ingest_text(self, text: str, source_name: str, additional_metadata: dict = None):
        """
        Split a string into chunks and ingest it into the Chroma collection.
        """
        if not text.strip():
            return 0
            
        chunks = self.text_splitter.split_text(text)
        
        documents = []
        metadatas = []
        ids = []
        
        for idx, chunk in enumerate(chunks):
            # Unique ID based on source and chunk index
            unique_str = f"{source_name}_chunk_{idx}"
            chunk_id = hashlib.md5(unique_str.encode()).hexdigest()
            
            meta = {
                "source": source_name,
                "chunk_index": idx,
                "total_chunks": len(chunks)
            }
            if additional_metadata:
                meta.update(additional_metadata)
                
            documents.append(chunk)
            metadatas.append(meta)
            ids.append(chunk_id)
            
        if documents:
            self.collection.upsert(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
        return len(documents)

    def ingest_file(self, file_path: str):
        """
        Ingest a single text or markdown file.
        """
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return 0
            
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            filename = os.path.basename(file_path)
            return self.ingest_text(content, source_name=filename, additional_metadata={"file_path": file_path})
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            return 0

    def ingest_directory(self, dir_path: str):
        """
        Scan directory and ingest all .txt, .md, .markdown files.
        """
        if not os.path.isdir(dir_path):
            print(f"Directory not found: {dir_path}")
            return 0
            
        total_chunks = 0
        for root, _, files in os.walk(dir_path):
            for file in files:
                if file.endswith(('.txt', '.md', '.markdown')):
                    full_path = os.path.join(root, file)
                    chunks_added = self.ingest_file(full_path)
                    total_chunks += chunks_added
                    
        return total_chunks

    def get_all_documents(self):
        """
        Return all documents currently in the store.
        """
        return self.collection.get()

    def reset_collection(self):
        """
        Delete all items in the collection.
        """
        try:
            # Drop collection, property will recreate it when accessed
            self.chroma_client.delete_collection(self.collection_name)
            return True
        except Exception as e:
            print(f"Error resetting collection: {e}")
            return False

    def delete_document(self, source_name: str) -> bool:
        """
        Delete a single document by its source name.
        """
        try:
            self.collection.delete(where={"source": source_name})
            return True
        except Exception as e:
            print(f"Error deleting document {source_name}: {e}")
            return False
