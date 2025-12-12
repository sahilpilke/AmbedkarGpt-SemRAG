# src/graph/entity_extractor.py

"""
Extracts entities and simple relations from semantic chunks.
Uses spaCy NER and a lightweight dependency-based SVO pattern.
"""

from typing import List, Dict, Any, Tuple
import spacy

_NLP = None


def _get_nlp():
    """Load spaCy model once and reuse."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def extract_entities_and_relations(
    chunks: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extract named entities and simple subject–verb–object relations.

    Args:
        chunks: List of semantic chunks, each containing an id and text.

    Returns:
        entities: List of unique detected entities.
        relations: List of extracted relations with source, target, relation verb, and chunk id.
    """
    nlp = _get_nlp()

    entity_index: Dict[tuple, Dict[str, Any]] = {}
    relations: List[Dict[str, Any]] = []

    for chunk in chunks:
        chunk_id = chunk.get("id")
        text = chunk.get("text", "").strip()
        if not text:
            continue

        doc = nlp(text)

        # --- Named Entity Extraction ---
        for ent in doc.ents:
            key = (ent.text.strip(), ent.label_)
            if not key[0]:
                continue

            if key not in entity_index:
                entity_index[key] = {
                    "id": len(entity_index),
                    "name": key[0],
                    "label": key[1],
                    "chunks": set(),
                }
            entity_index[key]["chunks"].add(chunk_id)

        # --- Relation Extraction (simple SVO heuristic) ---
        for sent in doc.sents:
            root = sent.root
            verb = root if root.pos_ == "VERB" else None

            if verb is None:
                for token in sent:
                    if token.pos_ == "VERB":
                        verb = token
                        break

            if verb is None:
                continue

            subjects = [t for t in verb.children if t.dep_ in ("nsubj", "nsubjpass")]
            objects = [t for t in verb.children if t.dep_ in ("dobj", "pobj", "attr", "dative")]

            if not subjects or not objects:
                continue

            for subj in subjects:
                for obj in objects:
                    src = subj.text.strip()
                    tgt = obj.text.strip()
                    if not src or not tgt:
                        continue

                    relations.append(
                        {
                            "source": src,
                            "target": tgt,
                            "relation": verb.lemma_,
                            "chunk_id": chunk_id,
                            "sentence": sent.text.strip(),
                        }
                    )

    # Convert entity index into a list
    entities = [
        {
            "id": data["id"],
            "name": name,
            "label": label,
            "chunks": sorted(list(data["chunks"])),
        }
        for (name, label), data in entity_index.items()
    ]

    return entities, relations
