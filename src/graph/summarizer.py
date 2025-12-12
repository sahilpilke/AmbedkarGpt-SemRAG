# src/graph/summarizer.py

"""
Community summarization.

Generate a short natural-language summary for each graph community
(using the provided LLM client). These summaries are used in global RAG.
"""

from typing import Dict, Any, List

import networkx as nx


def _build_community_prompt(community_id: int, node_names: List[str]) -> str:
    """
    Build a prompt asking the LLM to summarize a community based on its entity names.
    """
    joined = ", ".join(sorted(set(node_names)))
    prompt = f"""
You are analysing a knowledge graph built from the writings of Dr. B. R. Ambedkar.

The following entities belong to one thematic cluster:

{joined}

In 4-6 lines, describe the main theme or topic this set of entities represents.
Focus on the concepts and their relationships. Do not describe the list itself.
"""
    return prompt.strip()


def summarize_communities(
    graph: nx.MultiDiGraph,
    communities: List[Dict[str, Any]],
    llm_client,
    skip_noise: bool = True,
) -> Dict[int, str]:
    """
    Generate summaries for each community.

    Args:
        graph: Knowledge Graph.
        communities: List of community dicts with keys "id" and "nodes".
        llm_client: Object with a .generate(prompt: str) -> str method.
        skip_noise: If True, skip community id == -1.

    Returns:
        Mapping of community_id -> summary text.
    """
    summaries: Dict[int, str] = {}

    for comm in communities:
        cid = comm.get("id")
        if skip_noise and cid == -1:
            continue

        nodes = comm.get("nodes", [])
        if not nodes:
            continue

        node_names: List[str] = []
        for n in nodes:
            if n in graph.nodes and "name" in graph.nodes[n]:
                node_names.append(str(graph.nodes[n]["name"]))
            else:
                node_names.append(str(n))

        prompt = _build_community_prompt(cid, node_names)
        summary = llm_client.generate(prompt).strip()
        summaries[cid] = summary

    return summaries
