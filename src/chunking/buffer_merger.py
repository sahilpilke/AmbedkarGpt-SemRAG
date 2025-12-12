# src/chunking/buffer_merger.py

from typing import List, Tuple

def buffer_merge(
    sentences: List[str],
    buffer_size: int,
) -> Tuple[List[str], List[List[int]]]:
    """
    Creates contextual windows of sentences using a buffer.
    Example: buffer_size = 1 -> each sentence is merged with its previous
    and next sentence. Useful for preserving local context.
    """

    if not sentences:
        return [], []

    n = len(sentences)
    merged_texts: List[str] = []
    merged_indices: List[List[int]] = []

    b = max(0, int(buffer_size))

    for i in range(n):
        start = max(0, i - b)
        end = min(n, i + b + 1)

        idxs = list(range(start, end))
        window_sents = [sentences[j] for j in idxs]
        merged_text = " ".join(window_sents).strip()

        if merged_text:
            merged_texts.append(merged_text)
            merged_indices.append(idxs)

    return merged_texts, merged_indices
