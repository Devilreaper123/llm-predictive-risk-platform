from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEC_EXTRACTED_DIR = PROJECT_ROOT / "data" / "sec_filings_extracted"
INDEX_DIR = PROJECT_ROOT / "artifacts" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# Cap chunks if needed (set to None to use all)
MAX_CHUNKS: int | None = 500_000
BATCH_SIZE = 2000


def load_sec_files() -> List[Dict]:
    """
    Load cleaned SEC section files from data/sec_filings_extracted.
    """
    documents: List[Dict] = []

    if SEC_EXTRACTED_DIR.exists():
        for file in SEC_EXTRACTED_DIR.glob("*.txt"):
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"Failed to read {file}: {e}")
                continue

            stem = file.stem  # e.g. AAPL_0000320193-23-000106
            ticker = stem.split("_")[0] if "_" in stem else stem

            documents.append(
                {
                    "text": text,
                    "metadata": {
                        "filename": file.name,
                        "ticker": ticker,
                        "form_type": "10-K",
                        "accession": stem,
                    },
                }
            )

    if not documents:
        print(f"No extracted SEC filings found in {SEC_EXTRACTED_DIR}.")
    else:
        print(f"Loaded {len(documents)} extracted filings.")

    return documents


def build_chunks(docs: List[Dict]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )

    chunks: List[str] = []
    metadatas: List[Dict] = []

    for doc in docs:
        sub_chunks = splitter.split_text(doc["text"])
        for chunk in sub_chunks:
            chunks.append(chunk)
            metadatas.append(doc["metadata"])

    print(f"Created {len(chunks)} text chunks before capping.")

    if MAX_CHUNKS is not None and len(chunks) > MAX_CHUNKS:
        chunks = chunks[:MAX_CHUNKS]
        metadatas = metadatas[:MAX_CHUNKS]
        print(f"Capped chunks to {MAX_CHUNKS}.")

    print(f"Using {len(chunks)} text chunks.")
    return chunks, metadatas


def embed_and_store(chunks: List[str], metadatas: List[Dict]):
    embedder = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Building FAISS index in batches...")

    vectorstore = None
    total = len(chunks)
    n_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

    index_path = INDEX_DIR / "sec_faiss.index"

    for b in range(n_batches):
        start = b * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)

        batch_chunks = chunks[start:end]
        batch_metas = metadatas[start:end]

        print(f"  Embedding batch {b+1}/{n_batches} ({start}–{end} / {total})")

        if vectorstore is None:
            vectorstore = FAISS.from_texts(
                texts=batch_chunks,
                embedding=embedder,
                metadatas=batch_metas,
            )
        else:
            vectorstore.add_texts(
                texts=batch_chunks,
                metadatas=batch_metas,
            )

    vectorstore.save_local(str(index_path))
    print(f"FAISS index saved to: {index_path}")


def main():
    docs = load_sec_files()
    if not docs:
        return

    chunks, metadatas = build_chunks(docs)
    embed_and_store(chunks, metadatas)


if __name__ == "__main__":
    main()
