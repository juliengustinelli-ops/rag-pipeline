import os
import re
import numpy as np
from mistralai import Mistral

# In-memory vector store
# Each entry: { chunk_id, text, embedding, source, page_num }
vector_store: list = []

client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))


def chunk_text(text: str, source: str, page_num: int, chunk_size: int = 400, overlap: int = 50) -> list:
    """
    Split text into overlapping chunks using sentence-aware splitting.

    Strategy:
    1. Split into sentences first (respect sentence boundaries)
    2. Group sentences into chunks of ~chunk_size words
    3. Each chunk overlaps the previous by ~overlap words

    Why sentence-aware?
    Cutting mid-sentence loses meaning and confuses the embedding model.
    A chunk should always contain complete thoughts.
    """
    # Split into sentences using punctuation boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_words = []
    current_sentences = []

    for sentence in sentences:
        words = sentence.split()

        # If adding this sentence would exceed chunk_size, flush current chunk
        if len(current_words) + len(words) > chunk_size and current_words:
            chunk_text = " ".join(current_words)
            chunks.append({
                "text": chunk_text,
                "source": source,
                "page_num": page_num
            })

            # Overlap: keep last `overlap` words from current chunk
            overlap_words = current_words[-overlap:] if len(current_words) > overlap else current_words
            current_words = overlap_words + words
        else:
            current_words.extend(words)

    # Flush remaining words as final chunk
    if current_words:
        chunks.append({
            "text": " ".join(current_words),
            "source": source,
            "page_num": page_num
        })

    return chunks


def embed_chunks(chunks: list) -> list:
    """
    Call Mistral embeddings API for a list of chunks.
    Returns the same chunks with an 'embedding' field added.

    We batch all chunk texts in one API call to minimize latency and cost.
    Mistral's embed model returns a float vector per input text.
    """
    texts = [c["text"] for c in chunks]

    response = client.embeddings.create(
        model="mistral-embed",
        inputs=texts
    )

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = np.array(response.data[i].embedding, dtype=np.float32)

    return chunks


def add_to_store(chunks: list):
    """
    Add embedded chunks to the in-memory vector store.
    Assigns a unique chunk_id to each.
    """
    start_id = len(vector_store)
    for i, chunk in enumerate(chunks):
        vector_store.append({
            "chunk_id": start_id + i,
            "text": chunk["text"],
            "embedding": chunk["embedding"],
            "source": chunk["source"],
            "page_num": chunk["page_num"]
        })


def get_store_stats() -> dict:
    """Return basic stats about the current vector store."""
    sources = list(set(c["source"] for c in vector_store))
    return {
        "total_chunks": len(vector_store),
        "sources": sources
    }
