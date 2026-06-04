import asyncio
from typing import AsyncGenerator
from app.agents.researcher import ResearcherAgent
from app.agents.writer import WriterAgent
from langchain_groq import ChatGroq
from app.core.config import settings

class AgentSupervisor:
    def __init__(self, collection_name="nexus_docs"):
        self.researcher = ResearcherAgent(collection_name=collection_name)
        self.writer = WriterAgent()
        
        # LLM for planning and coordination
        self.llm = ChatGroq(
            model_name=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0.0
        )

    async def run_orchestrator(self, user_query: str, model_override: str = None) -> AsyncGenerator[dict, None]:
        """
        Run the multi-agent collaboration loop asynchronously.
        Yields JSON updates at each phase of execution.
        """
        yield {"step": "supervisor_start", "message": "Supervisor coordinating agents. Creating execution plan..."}
        await asyncio.sleep(0.5)

        # 1. Planning phase: Extract topic to research
        planning_prompt = f"""You are the Coordinator Supervisor. Given the user query, determine the exact technical topic or terms that the Researcher Agent needs to query from the database.

User Query: {user_query}

Provide only the search terms/topics, under 5 words. No other text.
Example Output:
cache threshold configuration
"""
        try:
            llm = self.llm
            if model_override and model_override != settings.GROQ_MODEL:
                llm = ChatGroq(
                    model_name=model_override,
                    api_key=settings.GROQ_API_KEY,
                    temperature=0.0
                )
            response = await llm.ainvoke(planning_prompt)
            research_topic = response.content.strip().lower()
            yield {
                "step": "plan_created", 
                "message": f"Execution plan: Research topic extracted as '{research_topic}'."
            }
        except Exception as e:
            research_topic = user_query
            yield {
                "step": "plan_error", 
                "message": f"Error planning: {e}. Defaulting topic to original query."
            }
            
        await asyncio.sleep(0.5)

        # 2. Researcher turn
        yield {
            "step": "agent_start", 
            "agent": "Researcher Agent", 
            "message": f"Researcher Agent is now searching the document store for '{research_topic}'..."
        }
        
        # Execute research in thread pool to prevent blocking the async loop
        loop = asyncio.get_event_loop()
        research_notes = await loop.run_in_executor(
            None, 
            self.researcher.research, 
            research_topic, 
            user_query,
            model_override
        )
        
        yield {
            "step": "agent_thought", 
            "agent": "Researcher Agent", 
            "message": "Analyzing search results and compiling research notes..."
        }
        await asyncio.sleep(0.5)
        
        yield {
            "step": "agent_complete", 
            "agent": "Researcher Agent", 
            "notes": research_notes,
            "message": "Researcher Agent finished compiling notes. Handing off to Writer Agent."
        }
        await asyncio.sleep(0.5)

        # 3. Writer turn
        yield {
            "step": "agent_start", 
            "agent": "Writer Agent", 
            "message": "Writer Agent is now structuring and polishing the research notes..."
        }
        
        # Compile report in thread pool
        final_report = await loop.run_in_executor(
            None, 
            self.writer.write_report, 
            research_notes, 
            user_query,
            model_override
        )
        
        yield {
            "step": "agent_complete", 
            "agent": "Writer Agent", 
            "report": final_report,
            "message": "Writer Agent successfully generated the final report."
        }
        await asyncio.sleep(0.5)

        # 4. Completion
        yield {
            "step": "supervisor_complete", 
            "answer": final_report, 
            "message": "Orchestrator run complete. Returning final report."
        }
