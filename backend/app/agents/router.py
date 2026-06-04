from langchain_groq import ChatGroq
from app.core.config import settings

class QueryRouter:
    def __init__(self):
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.0
        )

    def route_query(self, query: str, model_override: str = None) -> str:
        """
        Classify the query into one of the following:
        - SIMPLE: Conversational greetings, simple math, or general queries not needing reference material.
        - KNOWLEDGE: Questions seeking facts, explanations, or specifics about a topic that requires retrieval from the document store.
        - COMPLEX: Multi-step instructions, requests to research and compile/write a report, comparing multiple facts, or complex logic.
        
        Returns one of: "SIMPLE", "KNOWLEDGE", "COMPLEX".
        """
        prompt = f"""You are a query router gateway for an advanced enterprise AI platform. Your job is to classify the user's query into one of three execution paths:

1. SIMPLE: Conversational statements, greetings, jokes, simple calculations, or general questions that do not require external documents or research (e.g. "hi", "how are you?", "what is 2+2?", "tell me a joke").
2. KNOWLEDGE: Queries seeking specific information, facts, settings, details, or documentation (e.g., "what is the cache threshold?", "explain the ingestion pipeline", "what are the properties of X?").
3. COMPLEX: Multi-step requests, instructions to write a report, write a formal article, conduct comparative research, or perform structured analysis (e.g., "research X and write a summary report in a professional tone", "compare A and B and write a comparison guide").

User Query: {query}

Determine the correct classification. Output ONLY the word 'SIMPLE', 'KNOWLEDGE', or 'COMPLEX' in uppercase. Do not include explanation, punctuation, or formatting.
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
            verdict = response.content.strip().upper()
            if "COMPLEX" in verdict:
                return "COMPLEX"
            elif "KNOWLEDGE" in verdict:
                return "KNOWLEDGE"
            else:
                return "SIMPLE"
        except Exception as e:
            print(f"Error routing query: {e}")
            return "KNOWLEDGE" # Safe fallback
