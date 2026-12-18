"""Extract source and page references from retrieved documents."""

from langchain_core.documents import Document


def extract_sources(retrieved_documents: list[Document]) -> list[dict[str, object]]:
    """Return unique source/page references without changing documents.

    Missing source or page values are represented as ``None`` so every
    returned reference has the same predictable structure. The Day 3 loader
    records PDF pages starting at 1, so page values are preserved as-is.

    Args:
        retrieved_documents: Retrieved LangChain ``Document`` objects.

    Returns:
        Unique references with ``source`` and ``page`` fields, in retrieval
        order. Empty input returns an empty list.

    Raises:
        TypeError: If the input is not a list of LangChain Documents.
    """
    if not isinstance(retrieved_documents, list):
        raise TypeError("retrieved_documents must be a list of Document objects")

    references: list[dict[str, object]] = []
    seen: set[tuple[object, object]] = set()

    for document in retrieved_documents:
        if not isinstance(document, Document):
            raise TypeError("retrieved_documents must contain only Document objects")

        metadata = document.metadata or {}
        source = metadata.get("source")
        page = metadata.get("page")
        reference_key = (source, page)
        if reference_key in seen:
            continue

        seen.add(reference_key)
        references.append({"source": source, "page": page})

    return references
