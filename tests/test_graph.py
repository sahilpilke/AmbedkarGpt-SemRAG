import json

from src.graph.entity_extractor import extract_entities_and_relations
from src.graph.graph_builder import build_knowledge_graph
from src.graph.community_detector import detect_communities


def main():
    with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    entities, relations = extract_entities_and_relations(chunks)
    kg = build_knowledge_graph(entities, relations)

    print("Nodes:", len(kg.nodes))
    print("Edges:", len(kg.edges))

    node_to_comm, communities = detect_communities(kg, resolution=1.0, min_size=3)

    print("Total communities (including noise):", len(communities))
    # Show first few communities
    for comm in communities[:5]:
        print(f"Community {comm['id']} has {len(comm['nodes'])} nodes")


if __name__ == "__main__":
    main()
