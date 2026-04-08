"""
utils/llm.py
─────────────
Handles all communication with the Groq LLM API.

WHY GROQ?
  Groq offers a free tier with fast inference on open-source models
  like Llama 3.3 70B — no credit card required, perfect for learning.

HOW RAG PROMPTING WORKS:
  We don't just send the user's question to the LLM.
  We build a structured system prompt that contains:
    1. Retrieved document chunks  ← this is the "augmentation" in RAG
    2. Conversation history       ← this enables follow-up questions
    3. Clear rules for the LLM   ← prevents hallucination

  The LLM then answers ONLY based on what's in the prompt.
"""

import os
import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"


def call_groq(messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> str:
    """
    Send a list of messages to Groq and return the response text.

    Parameters
    ----------
    messages    : list of {"role": "system"|"user"|"assistant", "content": str}
    temperature : 0.0 = deterministic, 1.0 = creative (use low for factual Q&A)
    max_tokens  : maximum length of the response

    Returns
    -------
    The LLM's response as a plain string.
    """
    response = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
            "Content-Type":  "application/json",
        },
        json={
            "model":       GROQ_MODEL,
            "messages":    messages,
            "temperature": temperature,
            "max_tokens":  max_tokens,
        },
        timeout=60,
    )

    if response.status_code != 200:
        raise Exception(f"Groq API error {response.status_code}: {response.text}")

    return response.json()["choices"][0]["message"]["content"].strip()


def build_rag_prompt(context_chunks: list[dict], memory: list[dict]) -> str:
    """
    Build the system prompt that gets sent to the LLM on every question.

    Structure:
      [RULES]
      [DOCUMENT CONTEXT]   ← retrieved from FAISS
      [CONVERSATION HISTORY] ← last 6 turns from memory

    Teaching note:
      Print this string to see exactly what the LLM receives.
      Everything the LLM knows comes from this prompt — nothing else.
    """
    # Format retrieved chunks with source labels
    if context_chunks:
        context = "\n\n".join(
            f"[Source: {c['filename']} | chunk {c['chunk_index'] + 1}]\n{c['text']}"
            for c in context_chunks
        )
    else:
        context = "No relevant content found in the uploaded documents."

    # Keep only the last 6 turns to avoid token overflow
    recent_memory = memory[-6:]
    if recent_memory:
        history = "\n".join(
            f"Human: {m['human']}\nAI: {m['ai']}"
            for m in recent_memory
        )
    else:
        history = "No previous conversation."

    return f"""You are a helpful AI assistant that answers questions based on uploaded documents.

RULES:
- Answer ONLY based on the document context provided below.
- If the answer is not in the context, say "I couldn't find that in the uploaded documents."
- Always cite the source filename in your answer.
- Use the conversation history to understand follow-up questions.

DOCUMENT CONTEXT:
{context}

CONVERSATION HISTORY:
{history}

Answer the user's question based on the above context and history."""
