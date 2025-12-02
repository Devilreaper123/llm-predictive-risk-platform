from pathlib import Path
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "artifacts" / "index" / "sec_faiss.index"


class SECVectorStore:
    def __init__(self):
        embedder = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        print(f"Loading FAISS index from {INDEX_PATH}...")
        self.store = FAISS.load_local(
            folder_path=str(INDEX_PATH),
            embeddings=embedder,
            allow_dangerous_deserialization=True
        )

    def search(self, query: str, k: int = 4):
        """
        Return top-k relevant chunks as:
        [
            {"text": "...", "metadata": {...}, "score": float}
        ]
        """
        results = self.store.similarity_search_with_score(query, k=k)

        formatted = []
        for doc, score in results:
            formatted.append(
                {
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score),
                }
            )
        return formatted


# Manual test
if __name__ == "__main__":
    v = SECVectorStore()
    res = v.search("liquidity risk", k=3)
    print(res)
