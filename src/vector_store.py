"""Persist LangChain document chunks in a Chroma vector store."""

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma

COLLECTION_NAME = "rag_documents"
PERSIST_DIRECTORY = str(Path(__file__).resolve().parents[1] / "chroma_db")


def _document_id(document: Document) -> str:
    """Build a stable ID from a chunk's source position and content."""
    identity = {
        "source": document.metadata.get("source"),
        "page": document.metadata.get("page"),
        "start_index": document.metadata.get("start_index"),
        "page_content": document.page_content,
    }
    serialized = json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def create_vector_store(documents: list[Document], embedding_model) -> Chroma:
    """Create or open the persistent collection and add document chunks.

    Deterministic IDs make repeated ingestion of the same chunks idempotent
    with respect to record count. Existing collections are opened without
    deleting or recreating them.

    Args:
        documents: Chunked LangChain documents to store.
        embedding_model: Initialized LangChain-compatible embedding model.

    Returns:
        The initialized Chroma vector store.

    Raises:
        ValueError: If ``documents`` is empty.
        RuntimeError: If Chroma initialization, embedding, or storage fails.
    """
    if not documents:
        raise ValueError("Cannot create a vector store from an empty document list.")

    try:
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=PERSIST_DIRECTORY,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize Chroma collection '{COLLECTION_NAME}' "
            f"in '{PERSIST_DIRECTORY}'."
        ) from exc

    try:
        vector_store.add_documents(
            documents=documents,
            ids=[_document_id(document) for document in documents],
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not embed or store the documents in Chroma. Check the "
            "embedding model and persistent database directory."
        ) from exc

    return vector_store


def load_vector_store(embedding_model) -> Chroma:
    """Open and validate the existing persistent RAG collection.

    The collection is opened with creation disabled, so this function never
    creates a new collection or writes/re-embeds documents.

    Args:
        embedding_model: The same initialized embedding model used for
            Day 3 document ingestion.

    Returns:
        The existing, non-empty Chroma vector store.

    Raises:
        RuntimeError: If the collection cannot be opened or checked.
        ValueError: If the existing collection has no stored documents.
    """
    try:
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=PERSIST_DIRECTORY,
            create_collection_if_not_exists=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not open existing Chroma collection '{COLLECTION_NAME}' "
            f"in '{PERSIST_DIRECTORY}'. Run ingest.py to create it."
        ) from exc

    try:
        # Chroma.get is the installed integration's public read API. Fetching
        # one ID confirms the collection exists and contains stored chunks.
        existing_record = vector_store.get(limit=1, include=[])
    except Exception as exc:
        raise RuntimeError(
            f"Could not validate Chroma collection '{COLLECTION_NAME}'."
        ) from exc

    if not existing_record.get("ids"):
        raise ValueError(
            f"Chroma collection '{COLLECTION_NAME}' is empty. Run ingest.py first."
        )

    return vector_store
