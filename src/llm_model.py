"""Initialize the configured Groq chat model."""

import os

from dotenv import load_dotenv


def _optional_float(name: str, default: float) -> float:
    """Read an optional floating-point setting with a clear error."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def _optional_int(name: str, default: int | None) -> int | None:
    """Read an optional integer setting with a clear error."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def get_llm():
    """Load configuration and return an initialized ``ChatGroq`` model.

    Configuration is read from the process environment and, when present,
    the project's ``.env`` file. Credentials are never included in errors.

    Raises:
        ValueError: If required settings are missing or optional settings are
            invalid.
        RuntimeError: If the Groq integration cannot initialize the model.
    """
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing; set it in .env or the environment")

    model = os.getenv("GROQ_MODEL", "").strip()
    if not model:
        raise ValueError("GROQ_MODEL is missing; set it in .env or the environment")

    temperature = _optional_float("GROQ_TEMPERATURE", 0.0)
    max_tokens = _optional_int("GROQ_MAX_TOKENS", None)
    timeout = _optional_float("GROQ_TIMEOUT", 30.0)
    max_retries = _optional_int("GROQ_MAX_RETRIES", 2)

    if temperature < 0:
        raise ValueError("GROQ_TEMPERATURE must be zero or greater")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("GROQ_MAX_TOKENS must be greater than zero")
    if timeout <= 0:
        raise ValueError("GROQ_TIMEOUT must be greater than zero")
    if max_retries is None or max_retries < 0:
        raise ValueError("GROQ_MAX_RETRIES must be zero or greater")

    try:
        from langchain_groq import ChatGroq

        # ChatGroq reads GROQ_API_KEY from the environment; avoid passing or
        # exposing the secret in this module's configuration or diagnostics.
        return ChatGroq(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )
    except Exception as exc:
        # Avoid surfacing provider or configuration details that might include
        # sensitive request data; retain the original exception for debugging.
        raise RuntimeError("Could not initialize the configured Groq chat model") from exc
