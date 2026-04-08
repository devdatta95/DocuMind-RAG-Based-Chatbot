"""
utils/chunker.py
─────────────────
Splits a long document into smaller overlapping text chunks.

WHY CHUNKING?
  LLMs have a token limit — you can't feed an entire book into a prompt.
  Chunking breaks documents into manageable pieces that can be embedded
  and retrieved individually.

WHY OVERLAP?
  If a sentence falls right at the boundary of two chunks, overlap ensures
  it still appears fully in at least one chunk — so no context is lost.

         |<──── CHUNK 1 ────>|
                        |<──── CHUNK 2 ────>|
                   [OVERLAP]
"""

CHUNK_SIZE    = 800   # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between consecutive chunks


def chunk_text(text: str) -> list[str]:
    """
    Split text into overlapping chunks.

    Example:
        CHUNK_SIZE=10, CHUNK_OVERLAP=3, text="ABCDEFGHIJKLMNO"
        → ["ABCDEFGHIJ", "HIJKLMNO"]  (HIJ is the overlap)
    """
    chunks = []
    start  = 0

    while start < len(text):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP   # slide window forward

    return chunks
