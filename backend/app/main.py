import time
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.core.config import settings
from app.cache.vector_cache import SemanticCache
from app.rag.ingest import DocumentIngester
from app.rag.retriever import HybridRetriever
from app.rag.evaluator import SelfRAGEvaluator
from app.agents.router import QueryRouter
from app.agents.supervisor import AgentSupervisor
from langchain_groq import ChatGroq

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="NexusAI Server - Enterprise Multi-Agent & Advanced RAG Orchestrator"
)

# Set up CORS middleware to allow our frontend dashboard to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the actual frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Cache
try:
    semantic_cache = SemanticCache()
except Exception as e:
    print(f"Warning: Failed to initialize SemanticCache: {e}")
    semantic_cache = None

# Initialize RAG Components
try:
    document_ingester = DocumentIngester()
    hybrid_retriever = HybridRetriever()
    evaluator = SelfRAGEvaluator()
except Exception as e:
    print(f"Warning: Failed to initialize RAG components: {e}")
    document_ingester = None
    hybrid_retriever = None
    evaluator = None

# Initialize Agent components
try:
    query_router = QueryRouter()
    agent_supervisor = AgentSupervisor()
except Exception as e:
    print(f"Warning: Failed to initialize Agent components: {e}")
    query_router = None
    agent_supervisor = None

# Initialize LLM
llm = ChatGroq(
    model_name=settings.GROQ_MODEL, 
    api_key=settings.GROQ_API_KEY,
    temperature=0.7
)

class QueryRequest(BaseModel):
    query: str
    model: str = None

class QueryResponse(BaseModel):
    answer: str
    cached: bool
    latency_ms: float
    source_documents: list[dict] = None
    query_rewrites: list[str] = None
    logs: list[str] = None

class TextIngestRequest(BaseModel):
    text: str
    source_name: str
    metadata: dict = None

class DirectoryIngestRequest(BaseModel):
    directory_path: str

@app.get("/")
async def root():
    return {
        "status": "online",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs_url": "/docs"
    }

@app.get("/api/v1/health")
async def health_check():
    doc_count = 0
    if hybrid_retriever and hybrid_retriever.collection:
        try:
            doc_count = hybrid_retriever.collection.count()
        except Exception:
            pass
            
    return {
        "status": "healthy",
        "services": {
            "openai_api": "configured" if settings.OPENAI_API_KEY else "not_configured",
            "anthropic_api": "configured" if settings.ANTHROPIC_API_KEY else "not_configured",
            "groq_api": "configured" if settings.GROQ_API_KEY else "not_configured",
            "chroma_db": "ready"
        },
        "statistics": {
            "ingested_chunks": doc_count
        }
    }

@app.post("/api/v1/ask", response_model=QueryResponse)
async def ask_question(req: QueryRequest):
    if not settings.GROQ_API_KEY:
        raise HTTPException(status_code=400, detail="Groq API Key is missing or invalid.")
        
    start_time = time.time()
    
    # Instantiate dynamic LLM if model override is specified
    active_llm = llm
    if req.model and req.model != settings.GROQ_MODEL:
        try:
            active_llm = ChatGroq(
                model_name=req.model, 
                api_key=settings.GROQ_API_KEY,
                temperature=0.7
            )
        except Exception as e:
            print(f"Error instantiating model override {req.model}: {e}. Falling back to default.")
            active_llm = llm
            
    # 1. Check Semantic Cache
    if semantic_cache:
        cached_result = semantic_cache.check_cache(req.query)
        if cached_result:
            latency = (time.time() - start_time) * 1000
            return QueryResponse(
                answer=cached_result["response"],
                cached=True,
                latency_ms=round(latency, 2),
                logs=["Semantic cache hit. Response retrieved in milliseconds."]
            )
        
    # Check if we have documents in the vector store for RAG
    has_docs = False
    if hybrid_retriever and hybrid_retriever.collection:
        try:
            has_docs = hybrid_retriever.collection.count() > 0
        except Exception:
            has_docs = False

    # 2. RAG Route (if documents are available)
    if has_docs and hybrid_retriever and evaluator:
        logs = []
        max_retries = 2
        retries = 0
        current_query = req.query
        retrieved_docs = []
        rewrites = [current_query]
        
        while retries < max_retries:
            logs.append(f"Retrieval attempt {retries + 1} with query variant: '{current_query}'")
            # Retrieve documents
            retrieved_docs = hybrid_retriever.retrieve(current_query, top_k=3, do_rewrite=(retries > 0), model_override=req.model)
            doc_texts = [d["document"] for d in retrieved_docs]
            
            if not doc_texts:
                logs.append("No matching documents retrieved.")
                break
                
            # Grade document relevance
            is_relevant = evaluator.grade_documents_relevance(req.query, doc_texts, model_override=req.model)
            if is_relevant:
                logs.append("Relevance Grader: Retrieved documents contain relevant information.")
                break
            else:
                logs.append("Relevance Grader: Retrieved documents are not relevant. Attempting query rewriting...")
                rewritten = hybrid_retriever.rewrite_query(current_query, model_override=req.model)
                if rewritten:
                    current_query = rewritten[0]
                    rewrites.append(current_query)
                retries += 1
                
        if retrieved_docs:
            context = "\n\n".join([f"Source: {d['metadata'].get('source', 'Unknown')}\nContent: {d['document']}" for d in retrieved_docs])
            
            # Synthesize answer (Self-RAG loop to check for hallucinations)
            synthesis_attempts = 2
            answer_text = ""
            for attempt in range(synthesis_attempts):
                prompt = f"""You are a helpful assistant. Use the following pieces of context to answer the user's question. If you do not know the answer or if it's not in the context, say that you don't know based on the provided documents. Don't make things up.

Context:
{context}

Question: {req.query}

Answer:"""
                try:
                    response = active_llm.invoke(prompt)
                    answer_text = response.content if isinstance(response.content, str) else str(response.content)
                    
                    # Grader checks for hallucination
                    is_grounded = evaluator.grade_hallucination(doc_texts, answer_text, model_override=req.model)
                    if is_grounded:
                        logs.append(f"Hallucination Grader: Response is grounded in retrieved documents (Attempt {attempt + 1}).")
                        break
                    else:
                        logs.append(f"Hallucination Grader: Hallucination detected (Attempt {attempt + 1}). Regenerating response...")
                except Exception as e:
                    logs.append(f"Error during response synthesis attempt {attempt + 1}: {e}")
                    
            # Final check of answer relevance
            try:
                is_answer_relevant = evaluator.grade_answer_relevance(req.query, answer_text, model_override=req.model)
                logs.append(f"Answer Relevance Grader: {'Passed' if is_answer_relevant else 'Failed'}")
            except Exception as e:
                logs.append(f"Error grading answer relevance: {e}")

            # Store in cache
            if semantic_cache and answer_text:
                semantic_cache.set_cache(req.query, answer_text)
                
            latency = (time.time() - start_time) * 1000
            return QueryResponse(
                answer=answer_text,
                cached=False,
                latency_ms=round(latency, 2),
                source_documents=retrieved_docs,
                query_rewrites=rewrites,
                logs=logs
            )

    # 3. Direct LLM Fallback (if no documents ingested or RAG fails)
    try:
        logs = ["No ingested knowledge documents found. Falling back to direct LLM response."]
        response = active_llm.invoke(req.query)
        answer_text = response.content if isinstance(response.content, str) else str(response.content)
        
        # Store in Cache
        if semantic_cache:
            semantic_cache.set_cache(req.query, answer_text)
        
        latency = (time.time() - start_time) * 1000
        return QueryResponse(
            answer=answer_text,
            cached=False,
            latency_ms=round(latency, 2),
            logs=logs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/ingest/text")
def ingest_text_endpoint(req: TextIngestRequest):
    if not document_ingester:
        raise HTTPException(status_code=500, detail="Document ingester is not initialized.")
        
    try:
        chunks_added = document_ingester.ingest_text(
            text=req.text,
            source_name=req.source_name,
            additional_metadata=req.metadata
        )
        return {"status": "success", "chunks_added": chunks_added}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/ingest/directory")
def ingest_directory_endpoint(req: DirectoryIngestRequest):
    if not document_ingester:
        raise HTTPException(status_code=500, detail="Document ingester is not initialized.")
        
    try:
        chunks_added = document_ingester.ingest_directory(req.directory_path)
        return {"status": "success", "chunks_added": chunks_added}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/ingest/reset")
def reset_ingestion_endpoint():
    if not document_ingester:
        raise HTTPException(status_code=500, detail="Document ingester is not initialized.")
        
    try:
        success = document_ingester.reset_collection()
        if success:
            return {"status": "success", "message": "Knowledge documents collection reset successfully."}
        else:
            raise HTTPException(status_code=500, detail="Failed to reset document collection.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/v1/ingest/document/{source_name}")
def delete_document_endpoint(source_name: str):
    if not document_ingester:
        raise HTTPException(status_code=500, detail="Document ingester is not initialized.")
        
    try:
        success = document_ingester.delete_document(source_name)
        if success:
            return {"status": "success", "message": f"Document {source_name} deleted successfully."}
        else:
            raise HTTPException(status_code=500, detail=f"Failed to delete document {source_name}.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/ingest/documents")
def get_ingested_documents():
    if not document_ingester:
        raise HTTPException(status_code=500, detail="Document ingester is not initialized.")
        
    try:
        data = document_ingester.get_all_documents()
        documents = []
        if data and "metadatas" in data and data["metadatas"]:
            # Gather unique sources and count chunks
            sources = {}
            for meta in data["metadatas"]:
                source = meta.get("source", "Unknown")
                sources[source] = sources.get(source, 0) + 1
            documents = [{"source": k, "chunks": v} for k, v in sources.items()]
            
        return {"documents": documents, "total_chunks": len(data["ids"]) if data and "ids" in data else 0}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/api/v1/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            # Receive query from client
            data = await websocket.receive_json()
            query = data.get("query", "")
            model = data.get("model", None)
            if not query:
                continue

            # 1. Routing phase
            if query_router:
                path = query_router.route_query(query, model_override=model)
            else:
                path = "KNOWLEDGE"
                
            await websocket.send_json({"step": "route_verdict", "path": path, "message": f"Query routed to: {path}"})
            
            if path == "COMPLEX" and agent_supervisor:
                # Run the Multi-Agent Orchestrator
                async for update in agent_supervisor.run_orchestrator(query, model_override=model):
                    await websocket.send_json(update)
            else:
                # Run RAG or simple prompt, reusing our ask_question logic
                req = QueryRequest(query=query, model=model)
                try:
                    result = await ask_question(req)
                    
                    await websocket.send_json({
                        "step": "supervisor_complete",
                        "answer": result.answer,
                        "cached": result.cached,
                        "latency_ms": result.latency_ms,
                        "source_documents": result.source_documents,
                        "logs": result.logs,
                        "message": "Query complete."
                    })
                except Exception as e:
                    await websocket.send_json({
                        "step": "plan_error",
                        "message": f"Error executing query: {str(e)}"
                    })
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
    except Exception as e:
        print(f"WebSocket error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)

