from langchain_groq import ChatGroq
from app.core.config import settings

class WriterAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.6
        )

    def write_report(self, research_notes: str, user_query: str, model_override: str = None) -> str:
        """
        Write a polished, professional report/response based on research notes.
        """
        prompt = f"""You are a professional Technical Writer Agent. Your job is to take raw research notes and write a polished, comprehensive, and well-structured final report that directly answers the user's request.

User Request: {user_query}

Raw Research Notes:
{research_notes}

Write a high-quality final document.
- Create an engaging title and structure the report with professional markdown headings.
- Ensure the tone is corporate, expert, and professional.
- Do not make up facts. Stick strictly to the findings in the research notes.
- Use lists, bold text, and tables if it helps present the data more clearly.
- Add an executive summary at the beginning.

Polished Report:"""
        try:
            llm = self.llm
            if model_override and model_override != settings.GROQ_MODEL:
                llm = ChatGroq(
                    model_name=model_override,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0.6
                )
            response = llm.invoke(prompt)
            return response.content if isinstance(response.content, str) else str(response.content)
        except Exception as e:
            return f"Error writing report: {e}"
