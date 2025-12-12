# src/graph/graph_builder.py

"""
Builds a Knowledge Graph (KG) using NetworkX.

Nodes represent entities.
Edges represent relations extracted from text.
"""

from typing import List, Dict, Any
import networkx as nx


def build_knowledge_graph(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
) -> nx.MultiDiGraph:
    """
    Build a directed multigraph Knowledge Graph.

    Args:
        entities: List of extracted entities with id, name, label, and chunk ids.
        relations: Extracted relations with source, target, relation verb, and chunk id.

    Returns:
        A NetworkX MultiDiGraph where:
        - nodes store name, label, and chunks
        - edges store relation, chunk_id, and sentence
    """
    kg = nx.MultiDiGraph()

    # --- Add entity nodes ---
    for ent in entities:
        name = ent.get("name")
        if not name:
            continue

        label = ent.get("label", "ENTITY")
        chunks = ent.get("chunks", [])

        if name not in kg:
            kg.add_node(name, name=name, label=label, chunks=set(chunks))
        else:
            existing = kg.nodes[name].get("chunks", set())
            if not isinstance(existing, set):
                existing = set(existing)
            existing.update(chunks)
            kg.nodes[name]["chunks"] = existing

    # --- Add relations as directed edges ---
    for rel in relations:
        src = rel.get("source")
        tgt = rel.get("target")
        if not src or not tgt:
            continue

        relation_label = rel.get("relation", "")
        chunk_id = rel.get("chunk_id")
        sentence = rel.get("sentence", "")

        # Ensure source node exists
        if src not in kg:
            kg.add_node(src, name=src, label="UNKNOWN", chunks=set())
        if chunk_id is not None:
            src_chunks = kg.nodes[src].get("chunks", set())
            if not isinstance(src_chunks, set):
                src_chunks = set(src_chunks)
            src_chunks.add(chunk_id)
            kg.nodes[src]["chunks"] = src_chunks

        # Ensure target node exists
        if tgt not in kg:
            kg.add_node(tgt, name=tgt, label="UNKNOWN", chunks=set())
        if chunk_id is not None:
            tgt_chunks = kg.nodes[tgt].get("chunks", set())
            if not isinstance(tgt_chunks, set):
                tgt_chunks = set(tgt_chunks)
            tgt_chunks.add(chunk_id)
            kg.nodes[tgt]["chunks"] = tgt_chunks

        # Add edge with metadata
        kg.add_edge(
            src,
            tgt,
            relation=relation_label,
            chunk_id=chunk_id,
            sentence=sentence,
        )

    # Convert chunk sets into clean sorted lists
    for _, data in kg.nodes(data=True):
        chunks = data.get("chunks", set())
        if isinstance(chunks, set):
            data["chunks"] = sorted(list(chunks))

    return kg
