"""Run the PDF to Chroma ingestion pipeline."""

import sys
from pathlib import Path

from src.document_loader import load_pdf_document
from src.embedding_model import DEFAULT_MODEL_NAME, get_embedding_model
from src.text_splitter import split_documents
from src.vector_store import COLLECTION_NAME, PERSIST_DIRECTORY, create_vector_store


def run_ingestion(pdf_path: Path) -> int:
    """Load, split, embed, and persist one PDF, reporting progress."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF path does not exist: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"PDF path is not a file: {pdf_path}")

    print(f"[1/4] Loading PDF: {pdf_path}")
    documents = load_pdf_document(str(pdf_path))
    if not documents:
        raise ValueError("The PDF loader returned no documents.")
    print(f"      Loaded {len(documents)} page document(s).")

    print("[2/4] Splitting documents into chunks...")
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("Text splitting produced no chunks; nothing can be stored.")
    print(f"      Created {len(chunks)} chunk(s).")

    print(f"[3/4] Initializing embedding model: {DEFAULT_MODEL_NAME}")
    embedding_model = get_embedding_model()
    print("      Embedding model initialized.")

    print(f"[4/4] Storing chunks in Chroma collection '{COLLECTION_NAME}'...")
    vector_store = create_vector_store(chunks, embedding_model)
    stored_chunks = vector_store._collection.count()

    print(f"      Collection: {COLLECTION_NAME}")
    print(f"      Stored chunks: {stored_chunks}")
    print(f"      Persistence directory: {PERSIST_DIRECTORY}")
    print("      Ingestion completed successfully.")
    return stored_chunks


def main() -> int:
    """Run ingestion for the project's sample PDF and report failures cleanly."""
    pdf_path = Path(__file__).resolve().parent / "documents" / "sample.pdf"
    try:
        run_ingestion(pdf_path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
