# src/retrieval/vector_search.py

"""
Pure vector search helper used as a robust fallback.

Function:
- vector_search(query, chunks, model_name, top_k)
  returns top-k semantically similar chunks from the full chunk set.
"""

from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_EMBED_MODEL = None


def _get_embed_model(model_name: str) -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(model_name)
    return _EMBED_MODEL


def vector_search(
    query: str,
    chunks: List[Dict[str, Any]],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """
    Run semantic search over ALL chunks and return top_k results.
    Each result dict: {chunk_id, text, score, entities}
    """
    if not query or not query.strip():
        return []

    embed_model = _get_embed_model(model_name)

    # encode query
    query_vec = embed_model.encode([query], convert_to_numpy=True).reshape(1, -1)

    texts = []
    ids = []
    for ch in chunks:
        cid = ch.get("id")
        txt = ch.get("text", "")
        if cid is None or not txt.strip():
            continue
        ids.append(cid)
        texts.append(txt)

    if not texts:
        return []

    chunk_vecs = embed_model.encode(texts, convert_to_numpy=True)
    sims = cosine_similarity(query_vec, chunk_vecs)[0]

    results = []
    for cid, txt, score in zip(ids, texts, sims):
        results.append({
            "chunk_id": cid,
            "text": txt,
            "score": float(score),
            "entities": []
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
