"""Validate and preprocess user queries."""


def process_query(query: str) -> str:
    """Validate a question and remove surrounding whitespace.

    The question's wording and internal whitespace are left unchanged.

    Args:
        query: The user's question as a string.

    Returns:
        The question with leading and trailing whitespace removed.

    Raises:
        TypeError: If ``query`` is not a string.
        ValueError: If ``query`` is empty or contains only whitespace.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    # Strip only the edges so the user's wording is preserved.
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("query must not be empty or whitespace-only")

    return cleaned_query
