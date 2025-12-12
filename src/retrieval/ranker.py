# src/retrieval/ranker.py

"""
Simple ranking helper for retrieval results.
Sorts candidate items by a numeric score and optionally limits to top_k.
"""

from typing import List, Dict, Any


def rank_by_score(
    candidates: List[Dict[str, Any]],
    score_key: str = "score",
    top_k: int | None = None,
    descending: bool = True,
) -> List[Dict[str, Any]]:
    """Rank candidate dicts by the given score."""
    if not candidates:
        return []

    # Keep only items that contain the score key
    filtered = [c for c in candidates if score_key in c]

    ranked = sorted(
        filtered,
        key=lambda c: c.get(score_key, 0.0),
        reverse=descending,
    )

    return ranked[:top_k] if top_k is not None else ranked
