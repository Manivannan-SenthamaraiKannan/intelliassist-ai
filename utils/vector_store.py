"""
vector_store.py
---------------
Step 2 of IntelliAssist AI: turn document text into searchable vectors.

The three jobs in this file:
  1. chunk_text()   -> split long text into overlapping pieces of words
  2. build_index()  -> convert each chunk into an embedding (a vector of numbers
                       that captures meaning) and store them in a FAISS index
  3. search()       -> convert a question into an embedding and return the
                       chunks whose embeddings are closest to it

Why embeddings? Keyword search fails when a user asks "How do I get my money
back?" and the document says "refund policy." Embeddings match by meaning.
"""

from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # small, free, runs locally on your Mac


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.
    The first run downloads the model (~90 MB); later runs are fast.
    lru_cache means we don't reload it every time someone clicks a button.
    """
    return SentenceTransformer(MODEL_NAME)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into chunks of `chunk_size` words.

    Consecutive chunks share `overlap` words, so an idea that falls on the
    boundary between two chunks isn't lost.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap  # move forward, but keep some overlap
    return chunks


def build_index(chunks: list[str]):
    """
    Create embeddings for every chunk and store them in a FAISS index.

    Returns the FAISS index. Keep the original `chunks` list too, because
    the index only stores numbers, not the text.
    """
    model = get_embedding_model()

    # Convert all chunks to vectors in one batch (fast)
    embeddings = model.encode(chunks, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    # IndexFlatIP = exact search using inner product.
    # With normalized vectors, inner product equals cosine similarity,
    # a standard measure of how similar two meanings are (1.0 = identical).
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def search(query: str, index, chunks: list[str], top_k: int = 3):
    """
    Find the `top_k` chunks most similar in meaning to the query.

    Returns a list of (chunk_text, similarity_score) tuples, best match first.
    """
    model = get_embedding_model()
    query_vector = model.encode([query], normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype="float32")

    scores, ids = index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:  # FAISS returns -1 when there are fewer chunks than top_k
            continue
        results.append((chunks[idx], float(score)))
    return results
