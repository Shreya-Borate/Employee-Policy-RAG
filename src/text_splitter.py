"""Split LangChain documents into overlapping text chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into chunks while retaining their metadata.

    Each returned document carries its source metadata, including page and
    source when present, plus a ``start_index`` for its position in the input
    page content. An empty input returns an empty list.

    Args:
        documents: LangChain documents to split.

    Returns:
        The generated chunks as LangChain ``Document`` objects.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True,
    )
    return splitter.split_documents(documents)
