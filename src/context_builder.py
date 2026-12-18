"""Format retrieved LangChain documents into readable context."""

from langchain_core.documents import Document


def build_context(retrieved_documents: list[Document]) -> str:
    """Format non-empty document chunks with their available metadata.

    Args:
        retrieved_documents: Retrieved LangChain ``Document`` objects.

    Returns:
        A context string with chunks separated by clear delimiters, or an
        empty string when there are no usable documents.

    Raises:
        TypeError: If the input is not a list of LangChain Documents.
    """
    if not isinstance(retrieved_documents, list):
        raise TypeError("retrieved_documents must be a list of Document objects")

    formatted_chunks = []
    for document in retrieved_documents:
        if not isinstance(document, Document):
            raise TypeError("retrieved_documents must contain only Document objects")

        # Ignore blank chunks while leaving the source Document untouched.
        content = document.page_content.strip()
        if not content:
            continue

        chunk_number = len(formatted_chunks) + 1
        chunk_lines = [f"[Document {chunk_number}]"]
        metadata = document.metadata
        for field in ("source", "page", "start_index"):
            if field in metadata and metadata[field] is not None:
                label = "Start index" if field == "start_index" else field.capitalize()
                chunk_lines.append(f"{label}: {metadata[field]}")

        chunk_lines.extend(("", "Content:", content))
        formatted_chunks.append("\n".join(chunk_lines))

    # Keep each retrieved chunk visually distinct for downstream prompting.
    return "\n\n---\n\n".join(formatted_chunks)
