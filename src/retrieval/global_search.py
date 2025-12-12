# src/retrieval/global_search.py

"""
Global Graph RAG search (SemRAG-style).

Given a query, community summaries, and the knowledge graph, this:
1. Scores community summaries against the query.
2. Selects top-K communities.
3. Gathers chunks linked to those communities.
4. Scores those chunks and returns top-k results.
"""

from typing import Any, Dict, List, Tuple

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_EMBED_MODEL = None


def _get_embed_model(model_name: str) -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(model_name)
    return _EMBED_MODEL


def global_graph_rag_search(
    query: str,
    kg,
    chunks: List[Dict[str, Any]],
    community_summaries: Dict[int, str],
    communities: List[Dict[str, Any]],
    config: Dict[str, Any],
    top_k: int | None = None,
) -> List[Dict[str, Any]]:
    """
    Perform global graph RAG retrieval.

    Returns a list of dicts with keys:
      - chunk_id, text, score, communities
    """
    if not query or not query.strip():
        return []

    chunk_cfg = config.get("chunking", {})
    retr_cfg = config.get("retrieval", {})

    model_name = chunk_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    tau_chunk = float(retr_cfg.get("tau_chunk", 0.3))
    top_k_global = int(retr_cfg.get("top_k_global", 3))
    if top_k is None:
        top_k = int(retr_cfg.get("top_k_local", 5))

    # Build lookup for chunks by id
    chunk_by_id: Dict[int, Dict[str, Any]] = {}
    for ch in chunks:
        cid = ch.get("id")
        if cid is not None:
            chunk_by_id[cid] = ch

    if not chunk_by_id:
        return []

    # Encode query
    embed_model = _get_embed_model(model_name)
    query_vec = embed_model.encode([query], convert_to_numpy=True).reshape(1, -1)

    # Align communities with summaries
    comm_ids: List[int] = []
    comm_texts: List[str] = []
    for comm in communities:
        cid = comm.get("id")
        if cid is None:
            continue
        if cid not in community_summaries:
            continue
        summary_text = community_summaries[cid].strip()
        if not summary_text:
            continue
        comm_ids.append(cid)
        comm_texts.append(summary_text)

    if not comm_ids:
        return []

    comm_vecs = embed_model.encode(comm_texts, convert_to_numpy=True)
    sim_comms = cosine_similarity(query_vec, comm_vecs)[0]

    # Select top-K communities by similarity
    comm_scores: List[Tuple[int, float]] = list(zip(comm_ids, sim_comms))
    comm_scores.sort(key=lambda x: x[1], reverse=True)
    selected_comm_scores = comm_scores[:top_k_global]
    selected_comm_ids = [cid for cid, _ in selected_comm_scores]
    if not selected_comm_ids:
        return []

    # Map community id -> node list
    comm_nodes_map: Dict[int, List[Any]] = {c["id"]: c.get("nodes", []) for c in communities}

    # Collect candidate chunk ids and which communities they came from
    candidate_chunk_ids: Dict[int, List[int]] = {}
    for cid in selected_comm_ids:
        nodes = comm_nodes_map.get(cid, [])
        for node in nodes:
            if node not in kg.nodes:
                continue
            node_data = kg.nodes[node]
            node_chunks = node_data.get("chunks", [])
            for chunk_id in node_chunks:
                if chunk_id not in chunk_by_id:
                    continue
                candidate_chunk_ids.setdefault(chunk_id, []).append(cid)

    if not candidate_chunk_ids:
        return []

    # Score candidate chunks
    candidate_ids = list(candidate_chunk_ids.keys())
    candidate_texts = [chunk_by_id[cid]["text"] for cid in candidate_ids]

    chunk_vecs = embed_model.encode(candidate_texts, convert_to_numpy=True)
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
                "communities": candidate_chunk_ids[cid],
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]
