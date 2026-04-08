"""
============================================================
  DocuMind — Flask Backend
  Run: python flask_server.py
============================================================

All logic lives in utils/ — this file only defines API routes.

Endpoints:
  GET  /health      → check server is alive
  POST /upload      → parse + embed a document
  POST /chat        → RAG Q&A with memory
  POST /visualize   → generate chart from CSV/Excel
  POST /reset       → clear session data
  POST /memory      → return conversation history
"""

import os
import uuid
from flask import Flask, request, jsonify
from dotenv import load_dotenv

load_dotenv()  # load GROQ_API_KEY and NVIDIA_API_KEY from .env

from utils.document_parser import parse_file
from utils.vector_store    import make_session, add_document, search
from utils.llm             import call_groq, build_rag_prompt
from utils.visualizer      import generate_chart

app = Flask(__name__)

# ── Session store ─────────────────────────────────────────────────────────────
# Simple Python dict — each key is a session_id, value is a session dict
sessions = {}


# ─────────────────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "DocuMind server is running!"})


@app.route("/upload", methods=["POST"])
def upload():
    """
    1. Read the uploaded file
    2. Parse it into text (and DataFrame if CSV/Excel)
    3. Chunk → embed → store in FAISS
    """
    session_id = request.form.get("session_id", str(uuid.uuid4()))
    file       = request.files.get("file")

    if not file:
        return jsonify({"error": "No file provided"}), 400

    # Parse file into text
    parsed = parse_file(file.read(), file.filename)

    if parsed["error"]:
        return jsonify({"error": parsed["error"]}), 400
    if not parsed["text"]:
        return jsonify({"error": "Could not extract any text from the file."}), 400

    # Create session if first upload
    if session_id not in sessions:
        sessions[session_id] = make_session()

    session = sessions[session_id]

    # Store DataFrame for visualization (CSV/Excel only)
    if parsed["dataframe"] is not None:
        session["dataframe"] = parsed["dataframe"]

    # Chunk + embed + store in FAISS
    num_chunks = add_document(session, parsed["text"], file.filename)
    session["filenames"].append(file.filename)

    return jsonify({
        "session_id":    session_id,
        "filename":      file.filename,
        "num_chunks":    num_chunks,
        "has_dataframe": parsed["dataframe"] is not None,
        "message":       f"'{file.filename}' processed into {num_chunks} chunks.",
    })


@app.route("/chat", methods=["POST"])
def chat():
    """
    Full RAG pipeline:
      1. Embed the question
      2. Retrieve top-k similar chunks from FAISS
      3. Build prompt (chunks + memory)
      4. Call Groq LLM
      5. Save to memory
    """
    data       = request.get_json()
    session_id = data.get("session_id")
    question   = data.get("question", "").strip()
    top_k      = data.get("top_k", 5)

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    if session_id not in sessions:
        return jsonify({"error": "Session not found. Please upload a document first."}), 404

    session = sessions[session_id]

    # Step 1 & 2: Retrieve relevant chunks
    context_chunks = search(session, question, top_k=top_k)

    # Step 3: Build the RAG prompt
    system_prompt = build_rag_prompt(context_chunks, session["memory"])

    # Step 4: Call Groq
    answer = call_groq([
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": question},
    ])

    # Step 5: Save to memory
    session["memory"].append({"human": question, "ai": answer})

    return jsonify({
        "answer":       answer,
        "sources":      context_chunks,
        "memory_turns": len(session["memory"]),
    })


@app.route("/visualize", methods=["POST"])
def visualize():
    """
    Generate a matplotlib chart from the uploaded CSV/Excel.
    Groq writes the Python code; we execute it and return the image.
    """
    data       = request.get_json()
    session_id = data.get("session_id")
    query      = data.get("query", "").strip()

    if session_id not in sessions:
        return jsonify({"error": "Session not found."}), 404

    session = sessions[session_id]

    if session["dataframe"] is None:
        return jsonify({"error": "No CSV or Excel file found. Please upload one first."}), 400

    result = generate_chart(session["dataframe"], query)

    if result["error"]:
        return jsonify({"error": result["error"]}), 500

    return jsonify({
        "image_base64": result["image_base64"],
        "code":         result["code"],
    })


@app.route("/reset", methods=["POST"])
def reset():
    """Clear all data for a session."""
    session_id = request.get_json().get("session_id")
    sessions.pop(session_id, None)
    return jsonify({"message": "Session cleared."})


@app.route("/memory", methods=["POST"])
def get_memory():
    """Return the conversation history for the Memory Inspector tab."""
    session_id = request.get_json().get("session_id")
    memory     = sessions.get(session_id, {}).get("memory", [])
    return jsonify({"memory": memory})


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 DocuMind Server starting...")
    print("   Health check → http://localhost:5000/health\n")
    app.run(debug=True, port=5000)
