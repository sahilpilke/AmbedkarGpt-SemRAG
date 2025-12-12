# src/chunking/semantic_chunker.py

from typing import List, Dict, Any

import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

_NLP = None
_EMBED_MODEL = None


def _get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


def _get_embed_model(model_name: str):
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(model_name)
    return _EMBED_MODEL


def _approx_token_count(text: str) -> int:
    return len(text.split())


def split_into_sentences(text: str) -> List[str]:
    nlp = _get_nlp()
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


def semantic_chunk_document(text: str, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Convert a document into semantic chunks.

    Args:
        text: Full document text.
        config: Chunking configuration (embedding_model, similarity_threshold, max_tokens).

    Returns:
        List of chunk dicts with keys: id, text, sent_indices.
    """
    if not text or not text.strip():
        return []

    chunk_cfg = config.get("chunking", config)
    model_name = chunk_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    sim_threshold = float(chunk_cfg.get("similarity_threshold", 0.3))
    max_tokens = int(chunk_cfg.get("max_tokens", 1024))

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    embed_model = _get_embed_model(model_name)
    sentence_embeddings = embed_model.encode(sentences, convert_to_numpy=True, show_progress_bar=False)

    chunks: List[Dict[str, Any]] = []
    current_sent_indices: List[int] = [0]
    current_text = sentences[0]
    current_tokens = _approx_token_count(current_text)

    for i in tqdm(range(1, len(sentences)), desc="Semantic chunking"):
        sent = sentences[i]
        sent_emb = sentence_embeddings[i].reshape(1, -1)
        prev_emb = sentence_embeddings[i - 1].reshape(1, -1)

        sim = cosine_similarity(sent_emb, prev_emb)[0][0]
        sent_tokens = _approx_token_count(sent)

        if sim >= sim_threshold and (current_tokens + sent_tokens) <= max_tokens:
            current_sent_indices.append(i)
            current_text = current_text + " " + sent
            current_tokens += sent_tokens
        else:
            chunk_id = len(chunks)
            chunks.append(
                {
                    "id": chunk_id,
                    "text": current_text,
                    "sent_indices": current_sent_indices.copy(),
                }
            )
            current_sent_indices = [i]
            current_text = sent
            current_tokens = sent_tokens

    chunk_id = len(chunks)
    chunks.append(
        {
            "id": chunk_id,
            "text": current_text,
            "sent_indices": current_sent_indices.copy(),
        }
    )

    return chunks
