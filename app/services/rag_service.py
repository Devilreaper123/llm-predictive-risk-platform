from typing import Dict, List, Optional

import google.generativeai as genai

from .ml_service import THRESHOLD  # optional if you want to mention it
from app import config
from src.rag.query import SECVectorStore


# Configure Gemini client
genai.configure(api_key=config.GEMINI_API_KEY)

# Choose a Gemini model (flash is cheap/fast; pro is stronger)
GEMINI_MODEL_NAME = "gemini-2.5-pro"

_model = genai.GenerativeModel(GEMINI_MODEL_NAME)

# Lazy-load vector store
_vector_store: Optional[SECVectorStore] = None


def get_vector_store() -> SECVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = SECVectorStore()
    return _vector_store


def build_rag_prompt(
    query: str,
    retrieved_chunks: List[Dict],
    ml_context: Optional[Dict] = None,
) -> str:
    """
    Build a system-style prompt that tells Gemini to act like a risk analyst.
    """
    context_texts = []
    for i, item in enumerate(retrieved_chunks):
        meta = item.get("metadata", {})
        filename = meta.get("filename", "unknown_file")
        context_texts.append(
            f"[DOC {i+1} | {filename}]\n{item['text']}\n"
        )

    context_block = "\n\n".join(context_texts)

    ml_block = ""
    if ml_context:
        ml_block = (
            "Structured model context:\n"
            + "\n".join(f"- {k}: {v}" for k, v in ml_context.items())
            + "\n\n"
        )

    prompt = f"""
You are an experienced credit risk analyst at a bank. You are given:

1) A user's query about risk or financial condition.
2) Optional structured model context (probabilities, risk buckets, key drivers).
3) Excerpts from SEC 10-K style filings (MD&A, risk factors, etc.).

Your job is to:
- Provide a concise, well-structured risk analysis (3–6 bullet points).
- Highlight key financial / operational / liquidity risks.
- Reference the documents at a high level (e.g., "DOC 1" or "DOC 2") when citing evidence.
- If information is insufficient, clearly say what is missing or uncertain.

Be factual and avoid speculation.

User query:
{query}

{ml_block}
Document context:
{context_block}

Now write your risk analysis:
"""
    return prompt.strip()


def analyze_risk_with_rag(
    query: str,
    top_k: int = 4,
    ml_context: Optional[Dict] = None,
) -> Dict:
    """
    Main entry point: perform RAG risk analysis using Gemini.
    Returns a dict with summary + sources.
    """
    store = get_vector_store()
    retrieved = store.search(query, k=top_k)

    if not retrieved:
        return {
            "summary": "No relevant SEC filing context was found for this query.",
            "sources": [],
        }

    prompt = build_rag_prompt(query, retrieved, ml_context=ml_context)

    response = _model.generate_content(prompt)
    summary_text = response.text if hasattr(response, "text") else str(response)

    return {
        "summary": summary_text,
        "sources": retrieved,
    }
