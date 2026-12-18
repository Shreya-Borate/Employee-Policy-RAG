"""Create a local Hugging Face sentence embedding model."""

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Initialize and return a Hugging Face embedding model.

    Args:
        model_name: Hugging Face model identifier or local model path.

    Raises:
        RuntimeError: If the embedding model cannot be initialized or loaded.
    """
    try:
        return HuggingFaceEmbeddings(model_name=model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize embedding model '{model_name}'. "
            "Check that the model identifier is valid and the model is available locally or online."
        ) from exc
