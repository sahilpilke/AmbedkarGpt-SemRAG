# src/graph/community_detector.py

"""
Community detection for the Knowledge Graph.

We use the Louvain algorithm to group related entities into communities.
These communities help with global-level retrieval and summarization.
"""

from typing import Dict, Any, List, Tuple

import networkx as nx
import community as community_louvain  # python-louvain


def detect_communities(
    graph: nx.Graph,
    resolution: float = 1.0,
    min_size: int = 2,
) -> Tuple[Dict[Any, int], List[Dict[str, Any]]]:
    """
    Run Louvain community detection.

    Args:
        graph: Knowledge Graph.
        resolution: Louvain resolution parameter.
        min_size: Minimum nodes required for a valid community.

    Returns:
        node_to_comm: Mapping node -> community_id.
        communities: List of community dicts with id and nodes.
    """
    if graph.number_of_nodes() == 0:
        return {}, []

    # Louvain requires an undirected graph
    undirected_graph = (
        graph.to_undirected()
        if isinstance(graph, (nx.DiGraph, nx.MultiDiGraph))
        else graph
    )

    # node -> community_id
    partition = community_louvain.best_partition(
        undirected_graph,
        resolution=resolution,
    )

    comm_to_nodes: Dict[int, List[Any]] = {}
    for node, cid in partition.items():
        comm_to_nodes.setdefault(cid, []).append(node)

    node_to_comm: Dict[Any, int] = {}
    communities: List[Dict[str, Any]] = []
    noise_nodes: List[Any] = []
    new_id = 0

    for cid, nodes in comm_to_nodes.items():
        if len(nodes) < min_size:
            noise_nodes.extend(nodes)
        else:
            for n in nodes:
                node_to_comm[n] = new_id
            communities.append({"id": new_id, "nodes": nodes})
            new_id += 1

    # optional noise community
    if noise_nodes:
        for n in noise_nodes:
            node_to_comm[n] = -1
        communities.append({"id": -1, "nodes": noise_nodes})

    # store community ID on graph
    for node, cid in node_to_comm.items():
        if node in graph.nodes:
            graph.nodes[node]["community"] = cid

    return node_to_comm, communities
