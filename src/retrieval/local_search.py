# src/retrieval/local_search.py

"""
Local Graph RAG Search with robust fallback to dense vector search.

Flow:
- Try entity-aware local Graph RAG first.
- If that yields no strong results, fall back to dense vector search
  (external helper if available, otherwise internal fallback).
"""

from typing import Any, Dict, List, Tuple, Optional

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Optional external dense search helper
try:
    from src.retrieval.vector_search import vector_search  # type: ignore
except Exception:
    vector_search = None


_EMBED_MODEL: Optional[SentenceTransformer] = None


def _get_embed_model(model_name: str) -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(model_name)
    return _EMBED_MODEL


def _vector_search_fallback(
    query: str,
    chunks: List[Dict[str, Any]],
    model_name: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Semantic (vector) search across all chunks (internal fallback)."""
    if not query or not query.strip() or not chunks:
        return []

    embed_model = _get_embed_model(model_name)
    query_vec = embed_model.encode([query], convert_to_numpy=True).reshape(1, -1)

    texts: List[str] = []
    ids: List[int] = []
    for ch in chunks:
        cid = ch.get("id")
        txt = ch.get("text", "")
        if cid is None or not isinstance(txt, str) or not txt.strip():
            continue
        ids.append(cid)
        texts.append(txt)

    if not texts:
        return []

    chunk_vecs = embed_model.encode(texts, convert_to_numpy=True)
    sims = cosine_similarity(query_vec, chunk_vecs)[0]

    results: List[Dict[str, Any]] = []
    for cid, txt, score in zip(ids, texts, sims):
        results.append(
            {"chunk_id": cid, "text": txt, "score": float(score), "entities": []}
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]


def _call_vector_search(
    query: str,
    chunks: List[Dict[str, Any]],
    model_name: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Use external vector_search if available; otherwise use internal fallback."""
    if vector_search is not None:
        try:
            return vector_search(query, chunks, model_name=model_name, top_k=top_k)
        except Exception:
            return _vector_search_fallback(query, chunks, model_name, top_k)
    return _vector_search_fallback(query, chunks, model_name, top_k)


def local_graph_rag_search(
    query: str,
    kg,
    chunks: List[Dict[str, Any]],
    config: Dict[str, Any],
    history: Optional[List[str]] = None,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Local Graph RAG search with fallback.

    Args:
        query: user question.
        kg: knowledge graph (nodes expected to have "name" and "chunks").
        chunks: list of chunk dicts with "id" and "text".
        config: config dict with chunking and retrieval sections.
        top_k: optional override for number of results.

    Returns:
        List of retrieval dicts with keys: chunk_id, text, score, entities.
    """
    if not query or not query.strip():
        return []

    chunk_cfg = config.get("chunking", {})
    retr_cfg = config.get("retrieval", {})

    model_name = chunk_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    tau_entity = float(retr_cfg.get("tau_entity", 0.15))
    tau_chunk = float(retr_cfg.get("tau_chunk", 0.15))
    if top_k is None:
        top_k = int(retr_cfg.get("top_k_local", 8))

    # Build chunk lookup
    chunk_by_id: Dict[int, Dict[str, Any]] = {}
    for ch in chunks:
        cid = ch.get("id")
        if cid is not None:
            chunk_by_id[cid] = ch

    if not chunk_by_id:
        return []

    embed_model = _get_embed_model(model_name)
    query_vec = embed_model.encode([query], convert_to_numpy=True).reshape(1, -1)

    # Prepare entity names from KG
    entity_names: List[str] = []
    entity_nodes: List[Any] = []
    for node, data in kg.nodes(data=True):
        name = data.get("name", str(node)).strip()
        if not name:
            continue
        entity_names.append(name)
        entity_nodes.append(node)

    # If no entities, perform dense fallback
    if not entity_names:
        return _call_vector_search(query, chunks, model_name, top_k)

    # Encode entities
    try:
        entity_vecs = embed_model.encode(entity_names, convert_to_numpy=True)
    except Exception:
        return _call_vector_search(query, chunks, model_name, top_k)

    sim_entity = cosine_similarity(query_vec, entity_vecs)[0]

    # Select entities above threshold
    selected_entities: List[Tuple[Any, float]] = []
    for node, score in zip(entity_nodes, sim_entity):
        if score >= tau_entity:
            selected_entities.append((node, float(score)))

    if not selected_entities:
        return _call_vector_search(query, chunks, model_name, top_k)

    # Collect candidate chunks from selected entities
    candidate_chunk_ids: Dict[int, List[str]] = {}
    for node, _score in selected_entities:
        node_data = kg.nodes[node]
        node_name = node_data.get("name", str(node))
        node_chunks = node_data.get("chunks", []) or []
        for cid in node_chunks:
            if cid not in chunk_by_id:
                continue
            candidate_chunk_ids.setdefault(cid, []).append(node_name)

    if not candidate_chunk_ids:
        return _call_vector_search(query, chunks, model_name, top_k)

    # Score candidate chunks
    candidate_ids = list(candidate_chunk_ids.keys())
    candidate_texts = [chunk_by_id[cid]["text"] for cid in candidate_ids]

    try:
        chunk_vecs = embed_model.encode(candidate_texts, convert_to_numpy=True)
    except Exception:
        return _call_vector_search(query, chunks, model_name, top_k)

    sim_chunks = cosine_similarity(query_vec, chunk_vecs)[0]

    results: List[Dict[str, Any]] = []
    for cid, score in zip(candidate_ids, sim_chunks):
        if score < tau_chunk:
            continue
        ch = chunk_by_id[cid]
        results.append(
            {
                "chunk_id": cid,
                "text": ch.get("text", ""),
                "score": float(score),
                "entities": candidate_chunk_ids.get(cid, []),
            }
        )

    if not results:
        return _call_vector_search(query, chunks, model_name, top_k)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
