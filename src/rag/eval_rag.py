import json
from pathlib import Path

from app.services.rag_service import analyze_risk_with_rag

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "artifacts" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / "rag_eval.jsonl"


QUERIES = [
    "Summarize key liquidity and refinancing risks across these filings.",
    "What operational risks or supply chain vulnerabilities are most emphasized?",
    "Highlight regulatory and legal risks that could affect cash flows.",
]


def main():
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for q in QUERIES:
            print(f"Running RAG eval query: {q!r}")
            result = analyze_risk_with_rag(query=q, top_k=4, ml_context=None)

            record = {
                "query": q,
                "summary": result["summary"],
                "sources": result["sources"],
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nWrote RAG eval results to {OUT_PATH}")


if __name__ == "__main__":
    main()
