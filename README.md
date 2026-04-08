# 🧠 DocuMind

**Chat with your documents. Visualize your data. All with natural language.**

Upload a PDF, Word doc, CSV, or Excel file — then ask questions, get answers
with source citations, and generate charts just by describing them in plain English.

---

## ✨ Features

- **RAG-powered Q&A** — answers grounded in your documents, not hallucinations
- **Multi-document support** — upload multiple files in the same session
- **Conversation memory** — ask follow-up questions naturally
- **Data visualization** — describe any chart in plain English (CSV/Excel)
- **Source transparency** — see exactly which chunks were retrieved per answer
- **Memory Inspector** — view the full conversation context sent to the LLM

---

## 🔑 API Keys Required (both free)

| Service | Sign up | Used for |
|---------|---------|----------|
| **Groq** | https://console.groq.com | LLM answers + chart code generation |
| **NVIDIA NIM** | https://build.nvidia.com | Text embeddings |

---

## 🚀 Setup & Run

### Step 1 — Create a virtual environment

```bash
# Create the venv
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate

# Mac / Linux:
source venv/bin/activate
```

> You should see `(venv)` appear at the start of your terminal prompt.

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Set up API keys

```bash
# Windows
copy .env.example .env

# Mac / Linux
cp .env.example .env
```

Now open `.env` and fill in your two API keys:

```
GROQ_API_KEY=your_groq_key_here
NVIDIA_API_KEY=your_nvidia_key_here
```

### Step 4 — Start the Flask backend

Open a terminal (with venv activated) and run:

```bash
python flask_server.py
```

You should see:
```
🚀 DocuMind Server starting...
   Health check → http://localhost:5000/health
```

### Step 5 — Start the Streamlit frontend

Open a **second terminal** (activate venv here too), then run:

```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
DocuMind/
│
├── flask_server.py        ← Flask API — routes only, thin layer
├── streamlit_app.py       ← Streamlit UI — upload, chat, visualize, memory
│
├── utils/
│   ├── chunker.py         ← splits documents into overlapping chunks
│   ├── embedder.py        ← converts text to vectors via NVIDIA NIM
│   ├── vector_store.py    ← stores & searches vectors using FAISS
│   ├── llm.py             ← calls Groq LLM, builds RAG prompt
│   └── visualizer.py      ← generates matplotlib charts via Groq
│
├── requirements.txt
├── .env.example           ← copy to .env and add your keys
├── .gitignore
└── README.md
```

---

## 🧱 Architecture

```
User
 │
 ▼
Streamlit  (port 8501)
 │  HTTP
 ▼
Flask      (port 5000)
 ├── utils/document_parser.py  → PDF/DOCX/CSV/Excel → plain text
 ├── utils/chunker.py          → text → overlapping chunks
 ├── utils/embedder.py         → chunks → 1024-dim vectors (NVIDIA NIM)
 ├── utils/vector_store.py     → store & retrieve vectors (FAISS)
 ├── utils/llm.py              → build prompt + call Groq LLM
 └── utils/visualizer.py       → ask Groq to write chart code → execute
```

---

## 🧠 How RAG Works

```
UPLOAD PHASE
  File → parse text → split into chunks → embed chunks → store in FAISS

CHAT PHASE
  Question → embed question → search FAISS for top-k similar chunks
           → inject chunks + memory into system prompt
           → Groq LLM reads context → answers based only on documents
           → save (question, answer) to memory
```

---

## ⚙️ Configuration

Tune these in the relevant `utils/` file:

| Setting | File | Default | Effect |
|---------|------|---------|--------|
| `CHUNK_SIZE` | `chunker.py` | `800` chars | Smaller = more precise, Larger = more context |
| `CHUNK_OVERLAP` | `chunker.py` | `150` chars | Prevents sentences being cut at boundaries |
| `GROQ_MODEL` | `llm.py` | `llama-3.3-70b-versatile` | Swap to any model at console.groq.com |
| `MAX_CHARS` | `embedder.py` | `2000` chars | Max characters sent per embedding request |
| Top-k slider | Streamlit UI | `5` | How many chunks retrieved per question |

---

## 🔌 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/health` | Check if server is running |
| POST | `/upload` | Parse + embed an uploaded file |
| POST | `/chat` | Ask a question (RAG + memory) |
| POST | `/visualize` | Generate a chart (CSV/Excel only) |
| POST | `/reset` | Clear all session data |
| POST | `/memory` | Get conversation history |
