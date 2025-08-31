# src/rag_pipeline.py
import os
from typing import List, Dict, Any, Iterable
import google.generativeai as genai

from src.prompts import SYSTEM_PROMPT


# -------------------------
# Gemini LLM Loader
# -------------------------
def _get_llm():
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    if not api_key:
        raise ValueError("❌ GEMINI_API_KEY not set. Please add it to your .env file.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    def call_llm(prompt: str) -> str:
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"[Gemini API Error] {e}"

    return call_llm


def build_rag_chain():
    return _get_llm()


# -------------------------
# Confidence (from retriever scores)
# -------------------------
def similarity_confidence(docs: List[Any]) -> float:
    """Compute confidence from retrieval scores (lower distance -> higher confidence)."""
    if not docs:
        return 0.0
    scores = []
    for d in docs:
        # Support either attribute .score or metadata["score"]
        s = getattr(d, "score", None)
        if s is None:
            s = (d.metadata or {}).get("score", None)
        if s is None:
            continue
        scores.append(max(0.0, min(1.0, 1.0 - float(s))))
    if not scores:
        return 0.5 + 0.1 * len(docs)  # mild optimistic fallback
    return sum(scores) / len(scores)


# -------------------------
# Helpers
# -------------------------
def _format_context(docs: List[Any]) -> str:
    """Format docs with source filename + page number for the prompt."""
    parts = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        src = meta.get("source", "unknown")
        page = meta.get("page", "?")
        txt = d.page_content
        parts.append(f"[{i}] Source: {src} (p.{page})\n{txt}")
    return "\n\n".join(parts)


def _unique_sources(docs: Iterable[Any]) -> List[Dict[str, str]]:
    seen = set()
    out = []
    for d in docs:
        meta = d.metadata or {}
        key = (meta.get("source", "unknown"), meta.get("page", "?"))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "source": key[0],
            "page": key[1],
            "preview": d.page_content[:300]
        })
    return out


def _normalize_question(q: str) -> str:
    """Tiny normalizer to smooth common typos (e.g., 'asthama' -> 'asthma')."""
    q = (q or "").strip()
    fixes = {
        "asthama": "asthma",
        "diabates": "diabetes",
    }
    low = q.lower()
    for wrong, right in fixes.items():
        if wrong in low:
            q = q.lower().replace(wrong, right)
    return q


def filter_docs_by_latest(docs: List[Any], latest_file: str | None) -> List[Any]:
    """Keep docs from the most recent file; if none, return the original docs."""
    if not latest_file:
        return docs
    filtered = [d for d in docs if (d.metadata or {}).get("source") == latest_file]
    return filtered if filtered else docs


# -------------------------
# Hybrid Answer Generator
# -------------------------
def generate_answer(
    question: str,
    docs: List[Any],
    system_prompt: str = SYSTEM_PROMPT,
    latest_file: str | None = None,
    allow_general_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Behavior:
      1) If relevant docs exist -> prefer them, but ignore if irrelevant.
      2) If docs are missing/weak -> Gemini can fill gaps with general knowledge.
      3) Always provide a disclaimer.
    """
    question = _normalize_question(question)
    docs = filter_docs_by_latest(docs, latest_file)

    context = _format_context(docs)
    have_context = bool(context.strip())

    if have_context:
        prompt = f"""{system_prompt}

Context (from uploaded documents):
{context}

Question: {question}

Instructions:
- If the context clearly answers the question, use it and cite sources [1], [2].
- If the context is irrelevant or incomplete, IGNORE it and answer using general medical knowledge.
- Provide a clear, concise medical explanation.
- Always end with: "Disclaimer: This is not medical advice."
"""
    else:
        if allow_general_fallback:
            # ✅ General fallback to Gemini knowledge
            prompt = f"""{system_prompt}

No relevant document context was retrieved.

User Question: {question}

Instructions:
- Answer based on general medical knowledge.
- Be clear, concise, and professional.
- Always include: "Disclaimer: This is not medical advice."
"""
        else:
            # Strict doc-only mode
            prompt = f"""{system_prompt}

No relevant document context was retrieved for:

Question: {question}

Instructions:
- Respond that no relevant documents were found.
- Always include: "Disclaimer: This is not medical advice."
"""

    llm = build_rag_chain()
    answer = llm(prompt)

    return {
        "answer": answer,
        "confidence": similarity_confidence(docs),
        "sources": _unique_sources(docs) if have_context else []
    }
