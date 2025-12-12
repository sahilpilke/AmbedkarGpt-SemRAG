# src/pipeline/ambedkargpt.py

"""
Ambedkar SemRAG Pipeline - Step 1: PDF -> Semantic Chunks

This script:
1. Loads configuration from config.yaml
2. Reads Ambedkar_book.pdf from the data folder
3. Extracts all text from the PDF
4. Runs semantic chunking on the text
5. Saves chunks to data/processed/chunks.json

Later stages (KG, retrieval, LLM) will consume these chunks.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pypdf import PdfReader
from tqdm import tqdm

from src.chunking.semantic_chunker import semantic_chunk_document


# ----------------------------
# Config loading
# ----------------------------

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load YAML config file into a Python dict.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ----------------------------
# PDF loading
# ----------------------------

def load_pdf_text(pdf_path: str) -> str:
    """
    Read all pages from a PDF into a single text string.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    reader = PdfReader(pdf_path)
    pages = reader.pages

    all_text_parts: List[str] = []
    print(f"Reading PDF from {pdf_path} ...")
    for i, page in enumerate(tqdm(pages, desc="Reading pages")):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"Warning: failed to read page {i}: {e}")
            text = ""
        if text.strip():
            all_text_parts.append(text.strip())

    full_text = "\n\n".join(all_text_parts)
    return full_text


# ----------------------------
# Chunk saving
# ----------------------------

def save_chunks(chunks, output_path: str) -> None:
    """
    Save chunks as JSON to the given path.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(chunks)} chunks to {out_path}")


# ----------------------------
# Main pipeline
# ----------------------------

def main():
    # 1) Load config
    config = load_config("config.yaml")

    pdf_path = config["data"]["pdf_path"]
    chunks_path = config["data"]["chunks_path"]

    # 2) Load PDF text
    full_text = load_pdf_text(pdf_path)
    if not full_text.strip():
        raise SystemExit("PDF text is empty or unreadable.")

    print("\nRunning semantic chunking ...")
    chunks = semantic_chunk_document(full_text, config)

    print(f"Semantic chunking complete. Total chunks: {len(chunks)}")

    # 3) Save chunks
    save_chunks(chunks, chunks_path)

    print("\n[OK] Preprocessing step finished.")
    print("Next steps will use these chunks for KG building and retrieval.")


if __name__ == "__main__":
    main()
