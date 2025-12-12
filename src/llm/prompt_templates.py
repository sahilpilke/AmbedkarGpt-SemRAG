# src/llm/prompt_templates.py

"""
Prompt construction for the SemRAG-based Ambedkar QA system.
The goal is to create clean context blocks without exposing
chunk IDs or internal scoring.
"""

from typing import List, Dict, Any

BASE_INSTRUCTION = """
You are an AI assistant answering questions based ONLY on the writings of Dr. B. R. Ambedkar provided below.

Rules:
- Use ONLY the given context.
- Do NOT use outside knowledge.
- If the answer is not in the context, reply:
  "Information not available in the document."
- Keep the answer clear and simple.
""".strip()


def _format_context_block(title: str, items: List[Dict[str, Any]], max_items: int = 5) -> str:
    """Format retrieved items into a readable context block (no chunk IDs or scores)."""
    if not items:
        return ""

    lines = [f"### {title}"]

    for item in items[:max_items]:
        text = item.get("text", "").strip()
        if not text:
            continue

        entities = item.get("entities") or []
        communities = item.get("communities") or []

        meta = []
        if entities:
            meta.append("Entities: " + ", ".join(entities))
        if communities:
            meta.append("Communities: " + ", ".join(communities))

        if meta:
            lines.append(" | ".join(meta))

        lines.append(text)
        lines.append("")

    return "\n".join(lines).strip()


def build_answer_prompt(
    query: str,
    local_results: List[Dict[str, Any]] | None,
    global_results: List[Dict[str, Any]] | None,
) -> str:
    """Build the final LLM prompt using retrieved local and global context."""
    local_results = local_results or []
    global_results = global_results or []

    sections = []

    local_block = _format_context_block("Local Context", local_results)
    if local_block:
        sections.append(local_block)

    global_block = _format_context_block("Global Context", global_results)
    if global_block:
        sections.append(global_block)

    context_text = "\n\n".join(sections) if sections else "No relevant context was retrieved from the document."

    prompt = f"""{BASE_INSTRUCTION}

Context:
{context_text}

Question:
{query}

Answer:"""

    return prompt.strip()
