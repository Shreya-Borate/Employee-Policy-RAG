"""Retrieve relevant document chunks from an initialized vector store."""


def retrieve_documents(query_vector, vector_store, k: int = 3):
    """Retrieve the top ``k`` documents for a query embedding.

    Args:
        query_vector: A non-empty query embedding vector.
        vector_store: An initialized Chroma-compatible vector store.
        k: Maximum number of document chunks to return; must be positive.

    Returns:
        A list of LangChain ``Document`` objects. An empty list is returned
        when the store contains no matching documents.

    Raises:
        TypeError: If the vector is invalid or ``k`` is not an integer.
        ValueError: If the vector is empty or ``k`` is not positive.
        RuntimeError: If the vector store cannot perform the search.
    """
    if not isinstance(query_vector, (list, tuple)):
        raise TypeError("query_vector must be a list or tuple of numbers")
    if not query_vector:
        raise ValueError("query_vector must not be empty")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be a positive integer")
    if k <= 0:
        raise ValueError("k must be greater than zero")

    search = getattr(vector_store, "similarity_search_by_vector", None)
    if not callable(search):
        raise TypeError(
            "vector_store must provide a callable similarity_search_by_vector method"
        )

    try:
        # Return the integration's Documents directly to preserve content/metadata.
        return search(embedding=query_vector, k=k)
    except Exception as exc:
        raise RuntimeError("Failed to retrieve documents from the vector store.") from exc
