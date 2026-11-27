# 🤖 AI Research Assistant — Multi-Agent RAG System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Starlette_&_Uvicorn-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Next.js_15-000000?style=for-the-badge&logo=nextdotjs&logoColor=white"/>
  <img src="https://img.shields.io/badge/Multi--Agent-LangGraph_Workflow-8B5CF6?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <strong>AI Research Assistant</strong> is a full-stack Multi-Agent Retrieval-Augmented Generation (RAG) workspace. It coordinates four specialized agents—<strong>Research</strong>, <strong>Summarizer</strong>, <strong>Critic</strong>, and <strong>Editor</strong>—over a conditional graph pipeline with persistent SQLite conversation memory, multi-document vector indexing, and support for <strong>OpenAI</strong>, <strong>Google Gemini</strong>, and <strong>100% Offline Local Synthesis</strong>.
</p>

---

## 🏗️ Multi-Agent Workflow

```mermaid
flowchart TD
    START([User Query + Session]) --> research[1. Research Agent: Vector Search]
    research --> summarize[2. Summarizer Agent: Grounded Synthesis]
    summarize --> critique[3. Critic Agent: Fact & Gap Check]
    critique -->|Has Gaps| edit[4. Editor Agent: Refine Answer]
    critique -->|High Quality| skip[Skip Editor]
    edit --> END([Final Response + Workflow Log])
    skip --> END
```

---

## 🚀 Key Features

- **4-Agent Conditional Pipeline (`Research → Summarizer → Critic → [Editor | Skip]`):** Automatically inspects initial answers for missing context terms or gaps and triggers refinement only when needed.
- **Offline-First + Multi-Provider AI:**
  - **Offline Local Mode (Zero API Keys):** Runs out of the box using deterministic 384-dim n-gram hash embeddings, a NumPy `FlatL2` vector backend (or `faiss-cpu` when installed), and extractive multi-agent synthesis.
  - **OpenAI & Google Gemini:** Plug in `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env` for cloud LLM reasoning and embeddings.
- **Multi-Format Document Ingestion:** Supports `.pdf` (`pdfplumber` + `pypdf`), `.docx` (`python-docx`), `.html`/`.htm`, `.md`, and `.txt`.
- **Multi-Document Isolation & Persistent Memory:** Per-document vector stores (`/upload-v2`, `/ask-v2`, `DELETE /documents/{doc_id}`) plus SQLite-backed conversation sessions (`/sessions/*`).
- **Next.js + TailwindCSS Frontend:** Includes an interactive chat workspace (`ChatBox.tsx`), live pipeline visualizer (`AgentGraph.tsx`), and conversation history explorer (`pages/history.tsx`).

---

## 📁 Project Structure

```text
AI-Research-Assistant/
├── backend/
│   ├── main.py                         # Starlette ASGI REST API & routing
│   ├── config.py                       # Environment loader with built-in .env parser
│   ├── requirements.txt                # Python dependencies
│   ├── agents/
│   │   ├── agent_state.py              # Typed workflow state schema
│   │   ├── orchestrator.py             # Single-index & multi-doc orchestrator
│   │   ├── langgraph_workflow.py       # LangGraph StateGraph + lightweight local runner
│   │   ├── langgraph_nodes.py          # Node & conditional routing functions
│   │   ├── research_agent.py           # Vector retrieval agent
│   │   ├── summarizer_agent.py         # Grounded summarizer (Cloud + Offline)
│   │   ├── critic_agent.py             # Factual & coverage evaluator
│   │   └── editor_agent.py             # Refinement agent
│   ├── db/
│   │   ├── vector_backend.py           # FAISS with NumPy FlatL2 fallback
│   │   ├── faiss_store.py              # Legacy single-index store
│   │   ├── multi_doc_store.py          # Per-document vector store manager
│   │   └── sqlite_memory.py            # SQLite session & message persistence
│   ├── models/schemas.py               # Pydantic request/response models
│   ├── utils/
│   │   ├── document_parser.py          # PDF, DOCX, HTML, MD & TXT parser + chunker
│   │   ├── embeddings.py               # OpenAI, Gemini & offline 384-d embeddings
│   │   ├── llm_client.py               # Unified OpenAI/Gemini/Offline client
│   │   └── logger.py                   # Rotating file & console logger
│   └── tests/
│       └── test_research_assistant.py  # End-to-end API, multi-agent & parser tests
├── frontend/
│   ├── components/
│   │   ├── AgentGraph.tsx              # Multi-agent pipeline visualizer
│   │   └── ChatBox.tsx                 # Interactive document upload & chat UI
│   └── pages/
│       ├── index.tsx                   # Main workspace page
│       └── history.tsx                 # Session history & transcript browser
├── .env.example
├── LICENSE                             # MIT License
└── README.md
```

---

## 💻 Getting Started (Developers)

### Prerequisites

- **Python** `>= 3.11`
- **Node.js** `>= 18` *(for the Next.js frontend)*

### Step 1 — Clone the Repository

```bash
git clone https://github.com/adityasingh300/AI-Research-Assistant.git
cd AI-Research-Assistant
```

### Step 2 — Backend Setup & Tests

```bash
cd backend
pip install -r requirements.txt

# Run automated pytest suite (runs offline with zero API keys!)
pytest -v

# Start the backend API server
uvicorn main:app --reload --port 8000
```

*(Optional)* Copy `.env.example` to `.env` in the project root and add `OPENAI_API_KEY` or `GEMINI_API_KEY` to enable cloud LLM synthesis.

### Step 3 — Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:3000` for the UI and `http://localhost:8000/health` for the API.

---

## 👨‍💻 Author

**Aditya Kumar**  
*Full-Stack & AI Software Developer — Building scalable web applications, cross-platform mobile apps, real-time systems, and applied AI / agentic RAG tools.*

- **Core Stack:** Python, PyTorch, scikit-learn, LangGraph, Starlette/FastAPI, TypeScript / JavaScript, Next.js, Flutter & Dart, Laravel / PHP, SQLite / MySQL
- **Notable Projects:**
  - **AI Research Assistant** — Multi-agent (Research, Summarizer, Critic, Editor) RAG platform
  - **DocChatAI** — Multi-format Hybrid RAG document intelligence workspace
  - **ElectroRec AI** — Rank-based, User-CF, SVD & Hybrid recommender workbench
  - **ShopSense AI** — Multi-modal & hybrid e-commerce recommender with Starlette UI
  - **Chatter** — Real-time multi-channel WebSocket & SQLite chat platform
  - **FormCraft AI** — Full-stack AI-powered form builder with Laravel, React & Gemini
  - **MailFlow** — Cross-platform automated email scheduler in Flutter
- 💼 **LinkedIn:** [linkedin.com/in/aditya-kumar6](https://www.linkedin.com/in/aditya-kumar6/)
- 🐙 **GitHub:** [@adityasingh300](https://github.com/adityasingh300)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<p align="center">Made with ❤️ by Aditya Kumar</p>
