# NexusAI — Enterprise Multi-Agent & Advanced RAG Suite

NexusAI is a production-grade, self-correcting GenAI Orchestration platform built to manage complex reasoning and structured retrieval over enterprise knowledge bases. 

It features an intelligent **Query Router**, a **Self-RAG QA Evaluation** loop (document relevance, hallucination grading, answer matching), and a collaborative **Multi-Agent Supervisor** system.

---

## 🎨 System Interface Preview

Below is a preview of the dynamic, responsive glassmorphism Dashboard:

![NexusAI Dashboard Preview](assets/dashboard_preview.png)

---

## ⚙️ Core Architectures

### 1. Hybrid Retrieval & Query Rewriting
* **Ingestion**: Documents are split recursively into semantic chunks and embedded in ChromaDB.
* **Hybrid Search**: Combines Dense Vector embeddings with Sparse BM25 Keyword Search using **Reciprocal Rank Fusion (RRF)** (`1 / (60 + rank)`).
* **Optimizer**: Queries are dynamically rewritten using LLMs to maximize search coverage.

### 2. Self-RAG Corrective Evaluation
Features real-time grading steps to secure output quality:
* **Document Relevance Grader**: Filters out noisy/irrelevant chunks.
* **Hallucination Grader**: Validates if generated responses are strictly grounded in retrieved sources.
* **Answer Relevance Grader**: Validates if final responses address the user's prompt directly.

### 3. Multi-Agent Collaboration
* **Supervisor**: Generates step-by-step plans and orchestrates handoffs.
* **Researcher Agent**: Crawls data sources and builds detailed research notes.
* **Writer Agent**: Polishes notes into executive markdown reports.

### 4. Semantic Cache & Model Customization
* **Semantic Caching**: Stores past query-answer pairs and performs semantic distance checks to respond with sub-second latency and save API costs.
* **Dynamic LLM Selector**: Choose models (`Llama 3.3 70B`, `Llama 3.1 8B`, or `Mixtral 8x7B`) directly from the playground UI.

---

## 🛠️ Tech Stack

* **Frontend**: React (Vite) + Vanilla CSS + WebSockets (for live activity terminal streaming) + HTML5 Print formatting.
* **Backend**: FastAPI (Python) + LangChain + ChromaDB.
* **Containers**: Docker & Docker Compose.

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Docker installed, or Node.js (v18+) and Python (v3.10+) for local development.

### Option A: Running with Docker (Recommended)
1. Configure your API keys in `backend/.env`.
2. Run the services from the root folder:
   ```bash
   docker-compose up --build
   ```
3. Open your browser and navigate to `http://localhost:5173/`.

### Option B: Local Development Setup
#### 1. Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate # Or venv\Scripts\activate on Windows
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000 --reload
```

#### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Navigate to `http://localhost:5173/`.
