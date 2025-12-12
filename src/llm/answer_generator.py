# src/llm/answer_generator.py

"""
Answer generation pipeline (SemRAG).

Flow:
- Run local graph RAG search.
- Optionally run global graph RAG search.
- Combine and rank results.
- If none found, run dense vector fallback.
- Build prompt and call the LLM.
- Return answer and debug metadata.
"""

from typing import Any, Dict, List, Tuple, Optional

from src.retrieval.local_search import local_graph_rag_search
from src.retrieval.global_search import global_graph_rag_search
from src.retrieval.ranker import rank_by_score
from src.llm.prompt_templates import build_answer_prompt
from src.llm.llm_client import llm_client

# Optional dense search helper
try:
    from src.retrieval.vector_search import vector_search  # type: ignore
except Exception:
    vector_search = None


def _dense_fallback(
    query: str,
    chunks: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Final dense vector search fallback."""
    model_name = config.get("chunking", {}).get(
        "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
    )
    top_k = int(config.get("retrieval", {}).get("top_k_local", 8))
    if vector_search is not None:
        try:
            return vector_search(query, chunks, model_name=model_name, top_k=top_k)
        except Exception:
            return []
    return []


def answer_query(
    query: str,
    kg,
    chunks: List[Dict[str, Any]],
    config: Dict[str, Any],
    community_summaries: Optional[Dict[int, str]] = None,
    communities: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Generate an answer for a query using SemRAG retrieval + LLM.

    Returns:
        (answer, debug_info)
    """
    if not query or not query.strip():
        return "Please provide a non-empty question.", {}

    # Local retrieval
    local_results = local_graph_rag_search(query, kg, chunks, config)

    # Global retrieval (optional)
    global_results: List[Dict[str, Any]] = []
    if community_summaries is not None and communities is not None:
        global_results = global_graph_rag_search(
            query, kg, chunks, community_summaries, communities, config
        )

    # Combine and rank
    combined_results = (local_results or []) + (global_results or [])
    ranked_combined = rank_by_score(combined_results, score_key="score", top_k=None)

    # Dense fallback if nothing found
    if not ranked_combined:
        dense_results = _dense_fallback(query, chunks, config)
        ranked_combined = rank_by_score(dense_results, score_key="score", top_k=None)

    # No candidates -> explicit message
    if not ranked_combined:
        debug_info = {
            "local_results": local_results,
            "global_results": global_results,
            "combined_results": ranked_combined,
            "prompt": None,
        }
        return "Information not available in the document.", debug_info

    # Prepare prompt contexts
    top_k_local = int(config.get("retrieval", {}).get("top_k_local", 8))
    local_for_prompt = local_results[:top_k_local] if local_results else []
    global_for_prompt = global_results[:top_k_local] if global_results else []

    if not local_for_prompt and ranked_combined:
        local_for_prompt = ranked_combined[:top_k_local]

    prompt = build_answer_prompt(query, local_for_prompt, global_for_prompt)

    # Call LLM
    answer = llm_client.generate(prompt).strip()

    debug_info = {
        "local_results": local_results,
        "global_results": global_results,
        "combined_results": ranked_combined,
        "prompt": prompt,
    }

    return answer, debug_info
