import os
import chromadb
from rank_bm25 import BM25Okapi
from langchain_groq import ChatGroq
from app.core.config import settings

class HybridRetriever:
    def __init__(self, collection_name="nexus_docs"):
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)
        self.collection_name = collection_name
        
        # Groq LLM for query rewriting
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.0
        )

    @property
    def collection(self):
        return self.chroma_client.get_or_create_collection(name=self.collection_name)

    def rewrite_query(self, query: str, model_override: str = None) -> list[str]:
        """
        Rewrite the query using an LLM to generate search-optimized queries.
        Returns a list of rewritten queries.
        """
        prompt = f"""You are an expert AI search optimizer. Your task is to rewrite the user's input query into 2 search-optimized keyword queries that will retrieve the most relevant documents from a vector store and text search engine.

User Query: {query}

Provide exactly 2 search queries, one per line. Do not include any numbers, bullet points, introductory text, or explanation.
Example Output:
semantic cache threshold settings
how to configure cache threshold
"""
        try:
            llm = self.llm
            if model_override and model_override != settings.GROQ_MODEL:
                llm = ChatGroq(
                    model_name=model_override,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0.0
                )
            response = llm.invoke(prompt)
            content = response.content.strip()
            lines = [line.strip() for line in content.split("\n") if line.strip()]
            # Filter out numbering if the LLM didn't follow instructions
            cleaned_queries = []
            for line in lines:
                cleaned = line.lstrip("0123456789.- ")
                if cleaned:
                    cleaned_queries.append(cleaned)
            
            # Make sure we have at least the original query if anything fails
            if not cleaned_queries:
                cleaned_queries = [query]
            return cleaned_queries
        except Exception as e:
            print(f"Error rewriting query: {e}")
            return [query]

    def _get_all_docs_from_chroma(self):
        """
        Helper to fetch all documents and metadata from the collection.
        """
        results = self.collection.get(include=["documents", "metadatas"])
        return results["documents"], results["metadatas"], results["ids"]

    def retrieve(self, query: str, top_k: int = 4, do_rewrite: bool = True, model_override: str = None) -> list[dict]:
        """
        Perform hybrid retrieval combining vector search and BM25 text search.
        """
        # Check if collection is empty
        if self.collection.count() == 0:
            return []

        # 1. Query Rewriting (optional but default)
        search_queries = self.rewrite_query(query, model_override=model_override) if do_rewrite else [query]
        # Include original query just in case
        if query not in search_queries:
            search_queries.append(query)
            
        print(f"Search queries: {search_queries}")

        # Gather results from Vector search for all queries
        vector_results = {}
        for q in search_queries:
            results = self.collection.query(
                query_texts=[q],
                n_results=top_k * 2,
                include=["documents", "metadatas", "distances"]
            )
            
            if results["ids"] and results["ids"][0]:
                for idx, doc_id in enumerate(results["ids"][0]):
                    doc = results["documents"][0][idx]
                    meta = results["metadatas"][0][idx]
                    dist = results["distances"][0][idx]
                    
                    if doc_id not in vector_results:
                        vector_results[doc_id] = {
                            "id": doc_id,
                            "document": doc,
                            "metadata": meta,
                            "distance": dist,
                            "query": q
                        }

        # List of candidate documents from vector search
        vector_docs_list = list(vector_results.values())
        vector_docs_list.sort(key=lambda x: x["distance"])
        vector_ranks = {doc["id"]: idx for idx, doc in enumerate(vector_docs_list)}

        # 2. BM25 Keyword Search
        all_docs, all_metas, all_ids = self._get_all_docs_from_chroma()
        if not all_docs:
            return []
            
        tokenized_corpus = [doc.lower().split(" ") for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        
        bm25_ranks = {}
        for q in search_queries:
            tokenized_query = q.lower().split(" ")
            scores = bm25.get_scores(tokenized_query)
            
            doc_scores = [(all_ids[i], scores[i], all_docs[i], all_metas[i]) for i in range(len(all_docs))]
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (doc_id, score, doc_text, meta) in enumerate(doc_scores):
                if score > 0:
                    if doc_id not in bm25_ranks or rank < bm25_ranks[doc_id]["rank"]:
                        bm25_ranks[doc_id] = {
                            "rank": rank,
                            "score": score,
                            "id": doc_id,
                            "document": doc_text,
                            "metadata": meta
                        }

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60
        rrf_scores = {}
        all_candidate_ids = set(vector_ranks.keys()).union(set(bm25_ranks.keys()))
        
        for doc_id in all_candidate_ids:
            score = 0.0
            doc_content = None
            doc_metadata = None
            
            if doc_id in vector_ranks:
                rank = vector_ranks[doc_id]
                score += 1.0 / (rrf_k + rank)
                doc_content = vector_results[doc_id]["document"]
                doc_metadata = vector_results[doc_id]["metadata"]
                
            if doc_id in bm25_ranks:
                rank = bm25_ranks[doc_id]["rank"]
                score += 1.0 / (rrf_k + rank)
                if not doc_content:
                    doc_content = bm25_ranks[doc_id]["document"]
                    doc_metadata = bm25_ranks[doc_id]["metadata"]
            
            rrf_scores[doc_id] = {
                "id": doc_id,
                "document": doc_content,
                "metadata": doc_metadata,
                "rrf_score": score
            }
            
        fused_results = list(rrf_scores.values())
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        
        return fused_results[:top_k]
