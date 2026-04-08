"""
utils/embedder.py
──────────────────
Converts text into embedding vectors using NVIDIA NIM (free tier).

WHAT IS AN EMBEDDING?
  An embedding is a list of numbers (a vector) that represents the
  meaning of a piece of text. Texts with similar meaning will have
  vectors that are close together in vector space.

  "The cat sat on the mat"  →  [0.12, -0.34, 0.87, ...]  (1024 numbers)
  "A feline rested on a rug" →  [0.11, -0.31, 0.85, ...]  (very similar!)
  "Stock market crashes"     →  [-0.92, 0.44, -0.11, ...] (very different)

WHY TWO INPUT TYPES?
  "passage" → used when embedding document chunks (at upload time)
  "query"   → used when embedding the user's question (at search time)
  NVIDIA's model is trained differently for each — using the right type
  gives much better retrieval accuracy.

MODEL: nvidia/nv-embedqa-e5-v5
  Output: 1024-dimensional float vector per text
  Free tier: https://build.nvidia.com
"""

import os
import requests


NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/embeddings"
NVIDIA_MODEL   = "nvidia/nv-embedqa-e5-v5"
MAX_CHARS      = 2000   # safe character limit per text chunk


def get_embeddings(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    """
    Embed a list of texts and return a list of vectors.

    Parameters
    ----------
    texts      : list of strings to embed
    input_type : "passage" for document chunks, "query" for user questions

    Returns
    -------
    list of embedding vectors — one per input text
    """
    response = requests.post(
        NVIDIA_API_URL,
        headers={
            "Authorization": f"Bearer {os.getenv('NVIDIA_API_KEY')}",
            "Content-Type":  "application/json",
        },
        json={
            "input":           [t[:MAX_CHARS] for t in texts],
            "model":           NVIDIA_MODEL,
            "input_type":      input_type,
            "encoding_format": "float",
            "truncate":        "END",
        },
        timeout=30,
    )
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


def get_query_embedding(query: str) -> list[float]:
    """Convenience function — embed a single query string."""
    return get_embeddings([query], input_type="query")[0]
