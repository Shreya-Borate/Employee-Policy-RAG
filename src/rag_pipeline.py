"""Compose the existing Day 3 and Day 5 RAG components."""

from src.answer_generator import generate_answer
from src.context_builder import build_context
from src.embedding_model import get_embedding_model
from src.llm_model import get_llm
from src.prompt_builder import create_rag_prompt
from src.query_embedding import generate_query_embedding
from src.query_processor import process_query
from src.retriever import retrieve_documents
from src.source_tracker import extract_sources
from src.vector_store import load_vector_store


UNAVAILABLE_ANSWER = "The answer is not available in the provided document."

# Lazy module-level instances are reused for all subsequent questions.
_embedding_model = None
_vector_store = None
_llm = None


def _get_embedding_model():
    """Initialize the document-compatible embedding model once per process."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = get_embedding_model()
    return _embedding_model


def _get_vector_store(embedding_model):
    """Open the existing Chroma collection once per process."""
    global _vector_store
    if _vector_store is None:
        _vector_store = load_vector_store(embedding_model)
    return _vector_store


def _get_llm():
    """Initialize the configured Groq chat model once per process."""
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


def run_rag_pipeline(query: str) -> dict[str, object]:
    """Answer a question from the existing persistent document collection.

    Args:
        query: The user's question.

    Returns:
        A mapping with the answer, source references, and retrieved LangChain
        documents. When retrieval returns no usable context, the answer is the
        standard unavailable response and the source list is empty.

    Raises:
        TypeError: If the query is not a string.
        ValueError: If the query is blank or the vector collection is empty.
        RuntimeError: If model initialization, retrieval, or generation fails.
    """
    cleaned_query = process_query(query)
    embedding_model = _get_embedding_model()
    query_vector = generate_query_embedding(cleaned_query, embedding_model)
    vector_store = _get_vector_store(embedding_model)
    retrieved_documents = retrieve_documents(query_vector, vector_store, k=3)

    context = build_context(retrieved_documents)
    if not retrieved_documents or not context.strip():
        return {
            "answer": UNAVAILABLE_ANSWER,
            "sources": [],
            "retrieved_documents": retrieved_documents,
        }

    prompt_messages = create_rag_prompt(context, cleaned_query)
    answer = generate_answer(_get_llm(), prompt_messages)
    sources = extract_sources(retrieved_documents)

    return {
        "answer": answer,
        "sources": sources,
        "retrieved_documents": retrieved_documents,
    }
