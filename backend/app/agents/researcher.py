from app.rag.retriever import HybridRetriever
from langchain_groq import ChatGroq
from app.core.config import settings

class ResearcherAgent:
    def __init__(self, collection_name="nexus_docs"):
        self.retriever = HybridRetriever(collection_name=collection_name)
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.2
        )

    def research(self, topic: str, user_query: str, model_override: str = None) -> str:
        """
        Query the vector store for information regarding the topic,
        and synthesize a comprehensive research note.
        """
        # Retrieve documents
        docs = self.retriever.retrieve(topic, top_k=4, model_override=model_override)
        if not docs:
            context_text = "No stored documents found for this topic."
        else:
            context_text = "\n\n".join([f"Source: {d['metadata'].get('source', 'Unknown')}\nContent: {d['document']}" for d in docs])
            
        prompt = f"""You are an elite Researcher Agent. Your task is to investigate the following topic and write detailed, fact-based research notes.

User Request: {user_query}
Target Topic to Investigate: {topic}

Available Source Material:
{context_text}

Analyze the source material and write a highly detailed research brief.
- Extract all relevant facts, names, figures, configurations, and technical details.
- If the source material does not contain enough information, use your general knowledge but clearly mark what is general knowledge versus source material.
- Organize the findings with clear headings.

Research Notes:"""
        try:
            llm = self.llm
            if model_override and model_override != settings.GROQ_MODEL:
                llm = ChatGroq(
                    model_name=model_override,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0.2
                )
            response = llm.invoke(prompt)
            return response.content if isinstance(response.content, str) else str(response.content)
        except Exception as e:
            return f"Error conducting research: {e}"
