"""Generate embeddings for validated user queries."""

from src.query_processor import process_query


def generate_query_embedding(query: str, embedding_model) -> list[float]:
    """Validate a query and embed it with the supplied embedding model.

    Args:
        query: A processed user query as a string.
        embedding_model: An initialized model exposing ``embed_query``.

    Returns:
        The query embedding vector.

    Raises:
        TypeError: If the query is not a string or the model has no
            callable ``embed_query`` method.
        ValueError: If the query is empty or whitespace-only.
        RuntimeError: If the model fails to generate the query embedding.
    """
    cleaned_query = process_query(query)

    embed_query = getattr(embedding_model, "embed_query", None)
    if not callable(embed_query):
        raise TypeError("embedding_model must provide a callable embed_query method")

    try:
        return embed_query(cleaned_query)
    except Exception as exc:
        raise RuntimeError("Failed to generate an embedding for the query.") from exc
