"""
utils/vector_store.py
──────────────────────
Stores and searches document embeddings using FAISS.

WHAT IS FAISS?
  FAISS (Facebook AI Similarity Search) is a library for fast
  nearest-neighbour search over large collections of vectors.
  Given a query vector, it finds the most "similar" stored vectors.

HOW SIMILARITY WORKS HERE:
  We use cosine similarity — it measures the angle between two vectors.
  A score of 1.0 = identical meaning, 0.0 = completely unrelated.

  To use cosine similarity with FAISS's IndexFlatIP (inner product):
    → Normalize all vectors to unit length before storing/searching
    → Inner product of two unit vectors = cosine similarity ✓

SESSION ISOLATION:
  Each upload session gets its own FAISS index and chunk list.
  This keeps multiple users' documents completely separate.
"""

import numpy as np
import faiss

from utils.chunker  import chunk_text
from utils.embedder import get_embeddings, get_query_embedding


def make_session() -> dict:
    """
    Create a fresh empty session.

    Returns a dict with:
      index     → FAISS index (stores all embedding vectors)
      chunks    → list of {text, filename, chunk_index} — aligned with index
      memory    → conversation history [{human, ai}, ...]
      dataframe → pandas DataFrame if a CSV/Excel was uploaded
      filenames → names of all uploaded files
    """
    return {
        "index":     faiss.IndexFlatIP(1024),  # 1024 = NVIDIA embedding dimensions
        "chunks":    [],
        "memory":    [],
        "dataframe": None,
        "filenames": [],
    }


def add_document(session: dict, text: str, filename: str) -> int:
    """
    Chunk → embed → store in FAISS.

    Steps:
      1. Split text into overlapping chunks
      2. Send chunks to NVIDIA NIM to get embedding vectors
      3. Normalize vectors (required for cosine similarity)
      4. Add vectors to FAISS index
      5. Store chunk metadata (text, filename, position)

    Returns the number of chunks stored.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0

    # Get embeddings from NVIDIA NIM
    embeddings = get_embeddings(chunks, input_type="passage")

    # Convert to numpy float32 (FAISS requirement)
    vectors = np.array(embeddings, dtype="float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(vectors)

    # Store in FAISS — positions align with session["chunks"] list
    session["index"].add(vectors)

    for i, chunk in enumerate(chunks):
        session["chunks"].append({
            "text":        chunk,
            "filename":    filename,
            "chunk_index": i,
        })

    return len(chunks)


def search(session: dict, query: str, top_k: int = 5) -> list[dict]:
    """
    Find the top-k most relevant chunks for a query.

    Steps:
      1. Embed the query (using "query" input type)
      2. Normalize query vector
      3. Search FAISS for nearest neighbours
      4. Return matching chunks with their similarity scores

    Returns list of {text, filename, chunk_index, score}
    """
    if session["index"].ntotal == 0:
        return []

    # Embed and normalize the query
    query_vec = np.array([get_query_embedding(query)], dtype="float32")
    faiss.normalize_L2(query_vec)

    # Search — returns scores and index positions
    k = min(top_k, session["index"].ntotal)
    scores, indices = session["index"].search(query_vec, k)

    return [
        {**session["chunks"][idx], "score": round(float(score), 4)}
        for score, idx in zip(scores[0], indices[0])
        if idx != -1
    ]
