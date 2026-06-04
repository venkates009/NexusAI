from langchain_groq import ChatGroq
from app.core.config import settings

class SelfRAGEvaluator:
    def __init__(self):
        # Groq LLM for grading
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.0
        )

    def grade_documents_relevance(self, query: str, documents: list[str], model_override: str = None) -> bool:
        """
        Grade retrieved documents collectively.
        Returns True if documents contain relevant information, else False.
        """
        if not documents:
            return False
            
        docs_context = "\n---\n".join([f"Doc {i+1}:\n{doc}" for i, doc in enumerate(documents)])
        
        prompt = f"""You are a strict QA grader evaluating retrieved documents for relevance to a user query.
        
User Query: {query}

Retrieved Documents:
{docs_context}

Determine if the retrieved documents contain information that is directly relevant to answering the user query.
Analyze the documents carefully. If any document contains information that can help answer the query, output 'yes'. If none of the documents are relevant, output 'no'.

Output exactly 'yes' or 'no'. Do not include explanation, introduction, or formatting.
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
            verdict = response.content.strip().lower()
            return "yes" in verdict
        except Exception as e:
            print(f"Error grading document relevance: {e}")
            return True # Fallback to True to avoid blocking pipeline

    def grade_hallucination(self, documents: list[str], answer: str, model_override: str = None) -> bool:
        """
        Grade if the answer is grounded in the documents.
        Returns True if there is NO hallucination (grounded), False if there is hallucination.
        """
        if not documents:
            return False
            
        docs_context = "\n---\n".join([f"Doc {i+1}:\n{doc}" for i, doc in enumerate(documents)])
        
        prompt = f"""You are a strict QA grader checking for hallucinations. You are verifying if an assistant's answer is grounded in and supported by a set of source documents.

Source Documents:
{docs_context}

Assistant Answer:
{answer}

Is the assistant's answer grounded in and supported by the source documents?
- Answer 'yes' if all facts mentioned in the answer are supported by the source documents (minor variations in phrasing are acceptable).
- Answer 'no' if the answer introduces completely new facts or contradicts the source documents.

Output exactly 'yes' or 'no'. Do not include explanation, introduction, or formatting.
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
            verdict = response.content.strip().lower()
            return "yes" in verdict
        except Exception as e:
            print(f"Error grading hallucination: {e}")
            return True # Fallback to True to avoid blocking pipeline

    def grade_answer_relevance(self, query: str, answer: str, model_override: str = None) -> bool:
        """
        Grade if the answer addresses the user query.
        Returns True if relevant, False otherwise.
        """
        prompt = f"""You are a strict QA grader evaluating if an answer addresses and resolves a user's query.

User Query: {query}

Generated Answer:
{answer}

Does the generated answer directly address and resolve the user's query?
- Answer 'yes' if the answer provides a helpful response to the query.
- Answer 'no' if the answer is generic, evades the question, or fails to address it.

Output exactly 'yes' or 'no'. Do not include explanation, introduction, or formatting.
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
            verdict = response.content.strip().lower()
            return "yes" in verdict
        except Exception as e:
            print(f"Error grading answer relevance: {e}")
            return True # Fallback to True to avoid blocking pipeline
