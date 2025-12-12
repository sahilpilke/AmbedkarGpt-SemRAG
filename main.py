"""
Main entry point for the SemRAG-based Ambedkar QA system.

Prerequisites:
- config.yaml configured correctly
- Ambedkar_book.pdf present at data/pdf_path
- venv activated and requirements installed
"""

import json
import os
import pickle
from pathlib import Path

from src.pipeline.ambedkargpt import load_config, load_pdf_text, save_chunks
from src.chunking.semantic_chunker import semantic_chunk_document
from src.graph.entity_extractor import extract_entities_and_relations
from src.graph.graph_builder import build_knowledge_graph
from src.graph.community_detector import detect_communities
from src.graph.summarizer import summarize_communities
from src.llm.answer_generator import answer_query
from src.llm.llm_client import llm_client  # ensures model is ready


def ensure_chunks(config):
    """Load chunks from disk or create them from the PDF."""
    chunks_path = config["data"]["chunks_path"]
    pdf_path = config["data"]["pdf_path"]

    if os.path.exists(chunks_path):
        print(f"Loading chunks from {chunks_path} ...")
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        return chunks

    print("Chunks not found. Running PDF -> semantic chunking pipeline...")
    full_text = load_pdf_text(pdf_path)
    if not full_text.strip():
        raise SystemExit("PDF text is empty or unreadable.")

    chunks = semantic_chunk_document(full_text, config)
    print(f"Semantic chunking complete. Total chunks: {len(chunks)}")

    save_chunks(chunks, chunks_path)
    return chunks


def ensure_knowledge_graph(config, chunks):
    """Load KG from disk or build it from entities + relations."""
    kg_path = config["data"].get("kg_path", "data/processed/knowledge_graph.pkl")

    if os.path.exists(kg_path):
        print(f"Loading Knowledge Graph from {kg_path} ...")
        with open(kg_path, "rb") as f:
            kg = pickle.load(f)
        return kg

    print("Knowledge Graph not found. Building KG from chunks...")

    entities, relations = extract_entities_and_relations(chunks)
    print(f"Extracted {len(entities)} entities and {len(relations)} relations.")

    kg = build_knowledge_graph(entities, relations)
    print(f"Knowledge Graph built. Nodes: {len(kg.nodes)}, Edges: {len(kg.edges)}")

    Path(kg_path).parent.mkdir(parents=True, exist_ok=True)
    with open(kg_path, "wb") as f:
        pickle.dump(kg, f)

    return kg


def ensure_communities_and_summaries(config, kg):
    """Load or compute communities + their LLM summaries."""
    processed_dir = config["data"].get("processed_dir", "data/processed")
    communities_path = os.path.join(processed_dir, "communities.json")
    summaries_path = os.path.join(processed_dir, "community_summaries.json")

    if os.path.exists(communities_path) and os.path.exists(summaries_path):
        print(f"Loading communities from {communities_path} ...")
        with open(communities_path, "r", encoding="utf-8") as f:
            communities = json.load(f)

        print(f"Loading community summaries from {summaries_path} ...")
        with open(summaries_path, "r", encoding="utf-8") as f:
            community_summaries = json.load(f)

        # keys in JSON are strings; convert keys back to int
        community_summaries = {int(k): v for k, v in community_summaries.items()}
        return communities, community_summaries

    print("Communities / summaries not found. Running community detection...")

    # Simple, reasonable defaults; could also be read from config if desired
    node_to_comm, communities = detect_communities(kg, resolution=1.0, min_size=3)
    print(f"Detected {len(communities)} communities (including noise).")

    print("Generating community summaries via LLM (this may take some time)...")
    community_summaries = summarize_communities(kg, communities, llm_client)

    Path(processed_dir).mkdir(parents=True, exist_ok=True)

    with open(communities_path, "w", encoding="utf-8") as f:
        json.dump(communities, f, ensure_ascii=False, indent=2)

    # convert int keys to str for JSON
    summaries_serializable = {str(k): v for k, v in community_summaries.items()}
    with open(summaries_path, "w", encoding="utf-8") as f:
        json.dump(summaries_serializable, f, ensure_ascii=False, indent=2)

    return communities, community_summaries


def main():
    print("Loading configuration...")
    config = load_config("config.yaml")

    # 1) Ensure chunks exist
    chunks = ensure_chunks(config)

    # 2) Ensure Knowledge Graph exists
    kg = ensure_knowledge_graph(config, chunks)

    # 3) Ensure communities and summaries exist
    communities, community_summaries = ensure_communities_and_summaries(config, kg)

    # 4) Interactive QA loop
    print("\nSemRAG AmbedkarGPT ready.")
    print("Ask questions based on the Ambedkar book.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            query = input("Question: ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit"}:
                print("Goodbye.")
                break

            print("Generating answer...\n")
            answer, debug_info = answer_query(
                query,
                kg,
                chunks,
                config,
                community_summaries=community_summaries,
                communities=communities,
            )

            print("Answer:\n")
            print(answer)
            print("\n" + "-" * 60 + "\n")

        except KeyboardInterrupt:
            print("\nInterrupted. Exiting.")
            break
        except Exception as e:
            print(f"Error: {e}")
            break


if __name__ == "__main__":
    main()
