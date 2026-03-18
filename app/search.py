import os
import re
import math
import numpy as np
from mistralai import Mistral
from app.store import vector_store

client = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))


# ─────────────────────────────────────────────
# BM25 — Keyword Search (implemented from scratch)
# ─────────────────────────────────────────────
# BM25 (Best Match 25) is the ranking algorithm used by search engines
# like Elasticsearch and Solr. It improves on simple TF-IDF with two key ideas:
#   1. Term frequency saturation: a word appearing 100x isn't 100x more relevant than 1x
#   2. Document length normalization: a match in a short chunk is stronger than in a long one
#
# Formula per term:
#   score = IDF(term) * (tf * (k1+1)) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
#
# Tuning parameters (standard defaults):
#   k1 = 1.5  — controls term frequency saturation
#   b  = 0.75 — controls length normalization strength

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list:
    """
    Lowercase and split text into word tokens.
    Remove punctuation and short tokens (len < 2).
    No stemming — keeps it simple and explainable.
    """
    text = text.lower()
    tokens = re.findall(r'\b[a-z]{2,}\b', text)
    return tokens


def build_bm25_index(chunks: list) -> dict:
    """
    Build an inverted index from the chunk list.
    Returns a dict with everything BM25 scoring needs:
      - doc_freqs: how many chunks each term appears in
      - term_freqs: per-chunk term frequency counts
      - doc_lengths: word count per chunk
      - avg_doc_length: mean word count across all chunks
      - N: total number of chunks
    """
    doc_freqs = {}      # term → number of chunks containing it
    term_freqs = []     # per-chunk { term: count }
    doc_lengths = []    # word count per chunk

    for chunk in chunks:
        tokens = tokenize(chunk["text"])
        doc_lengths.append(len(tokens))

        # Count term frequency within this chunk
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        term_freqs.append(tf)

        # Count how many chunks each term appears in (document frequency)
        for term in set(tokens):
            doc_freqs[term] = doc_freqs.get(term, 0) + 1

    avg_doc_length = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1

    return {
        "doc_freqs": doc_freqs,
        "term_freqs": term_freqs,
        "doc_lengths": doc_lengths,
        "avg_doc_length": avg_doc_length,
        "N": len(chunks)
    }


def bm25_score(query: str, index: dict, top_k: int = 5) -> list:
    """
    Score all chunks against a query using BM25.
    Returns the top_k chunks sorted by score descending.
    """
    if not index or index["N"] == 0:
        return []

    query_tokens = tokenize(query)
    N = index["N"]
    scores = np.zeros(N)

    for term in query_tokens:
        if term not in index["doc_freqs"]:
            continue

        df = index["doc_freqs"][term]

        # IDF: terms appearing in fewer docs are more informative
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

        for i in range(N):
            tf = index["term_freqs"][i].get(term, 0)
            if tf == 0:
                continue

            doc_len = index["doc_lengths"][i]
            avg_dl = index["avg_doc_length"]

            # BM25 term score with saturation + length normalization
            numerator = tf * (K1 + 1)
            denominator = tf + K1 * (1 - B + B * doc_len / avg_dl)
            scores[i] += idf * (numerator / denominator)

    # Get top_k chunk indices sorted by score
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "chunk_id": vector_store[idx]["chunk_id"],
                "text": vector_store[idx]["text"],
                "source": vector_store[idx]["source"],
                "page_num": vector_store[idx]["page_num"],
                "bm25_score": float(scores[idx])
            })

    return results


# ─────────────────────────────────────────────
# Semantic Search — Cosine Similarity
# ─────────────────────────────────────────────

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.
    Returns a value between -1 and 1 (higher = more similar).
    Formula: dot(a, b) / (||a|| * ||b||)
    """
    dot = np.dot(vec_a, vec_b)
    norm = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def semantic_search(query_embedding: np.ndarray, top_k: int = 5) -> list:
    """
    Score all chunks against the query embedding using cosine similarity.
    Returns top_k chunks sorted by similarity descending.
    """
    if not vector_store:
        return []

    scores = []
    for chunk in vector_store:
        sim = cosine_similarity(query_embedding, chunk["embedding"])
        scores.append((sim, chunk))

    scores.sort(key=lambda x: x[0], reverse=True)

    return [
        {
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "source": chunk["source"],
            "page_num": chunk["page_num"],
            "semantic_score": score
        }
        for score, chunk in scores[:top_k]
    ]


# ─────────────────────────────────────────────
# Reciprocal Rank Fusion (RRF)
# ─────────────────────────────────────────────
# RRF combines two ranked lists into one without needing to normalize scores.
# Formula: RRF_score(chunk) = Σ 1 / (rank + k)
# where rank is the chunk's position in each list (1-indexed) and k=60 (standard constant).
#
# Why RRF over score averaging?
# BM25 and cosine similarity are on completely different scales.
# Averaging them directly would let one dominate. RRF only uses rank position,
# so both lists contribute equally regardless of their score ranges.

RRF_K = 60


def reciprocal_rank_fusion(semantic_results: list, bm25_results: list, top_k: int = 5) -> list:
    """
    Merge semantic and BM25 results using Reciprocal Rank Fusion.
    Returns unified top_k results sorted by combined RRF score.
    """
    rrf_scores = {}

    for rank, result in enumerate(semantic_results):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, {"score": 0, "data": result})
        rrf_scores[cid]["score"] += 1 / (rank + 1 + RRF_K)

    for rank, result in enumerate(bm25_results):
        cid = result["chunk_id"]
        if cid not in rrf_scores:
            rrf_scores[cid] = {"score": 0, "data": result}
        rrf_scores[cid]["score"] += 1 / (rank + 1 + RRF_K)

    sorted_chunks = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)

    return [
        {
            **item["data"],
            "rrf_score": item["score"]
        }
        for item in sorted_chunks[:top_k]
    ]


# ─────────────────────────────────────────────
# Hybrid Search — Main Entry Point
# ─────────────────────────────────────────────

def embed_query(query: str) -> np.ndarray:
    """
    Embed the user query using Mistral embeddings.
    Uses the same model as ingestion so vectors are comparable.
    """
    response = client.embeddings.create(
        model="mistral-embed",
        inputs=[query]
    )
    return np.array(response.data[0].embedding, dtype=np.float32)


def hybrid_search(query: str, top_k: int = 5) -> dict:
    """
    Full hybrid search pipeline:
      1. Embed the query (Mistral)
      2. Run semantic search (cosine similarity)
      3. Run BM25 keyword search
      4. Merge both result lists with RRF
      5. Return top_k chunks + the best similarity score for threshold checks

    The best_score returned is the top semantic similarity score.
    Used downstream to decide if evidence is strong enough to answer.
    """
    if not vector_store:
        return {"chunks": [], "best_score": 0.0}

    # Step 1 — embed query
    query_embedding = embed_query(query)

    # Step 2 — semantic search
    semantic_results = semantic_search(query_embedding, top_k=top_k * 2)

    # Step 3 — BM25 keyword search
    bm25_index = build_bm25_index(vector_store)
    bm25_results = bm25_score(query, bm25_index, top_k=top_k * 2)

    # Step 4 — RRF fusion
    fused = reciprocal_rank_fusion(semantic_results, bm25_results, top_k=top_k)

    # Best semantic score for downstream threshold check
    best_score = semantic_results[0]["semantic_score"] if semantic_results else 0.0

    return {
        "chunks": fused,
        "best_score": best_score
    }
