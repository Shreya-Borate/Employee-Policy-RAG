"""Generate a final answer from formatted LangChain chat messages."""

from collections.abc import Mapping


def _content_to_text(content) -> str:
    """Convert common LangChain response content shapes to plain text."""
    if isinstance(content, str):
        return content.strip()

    # Multimodal responses can contain blocks; collect only textual content.
    if isinstance(content, (list, tuple)):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, Mapping):
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "\n".join(part for part in text_parts if part.strip()).strip()

    if isinstance(content, Mapping):
        text = content.get("text")
        if isinstance(text, str):
            return text.strip()

    # Handle scalar or custom content objects without assuming string methods.
    return str(content).strip() if content is not None else ""


def generate_answer(llm, prompt_messages) -> str:
    """Invoke an initialized chat model and return its text response.

    Args:
        llm: An initialized LangChain chat model.
        prompt_messages: Non-empty messages formatted by the prompt builder.

    Returns:
        The model response as a clean string.

    Raises:
        TypeError: If messages are not provided as a list or tuple.
        ValueError: If messages are empty or the response contains no text.
        RuntimeError: If invocation fails or returns no response content.
    """
    if not isinstance(prompt_messages, (list, tuple)):
        raise TypeError("prompt_messages must be a list or tuple of chat messages")
    if not prompt_messages:
        raise ValueError("prompt_messages must not be empty")

    try:
        response = llm.invoke(prompt_messages)
    except Exception as exc:
        raise RuntimeError("LLM invocation failed while generating an answer") from exc

    if not hasattr(response, "content"):
        raise RuntimeError("LLM response does not contain a content field")

    answer = _content_to_text(response.content)
    if not answer:
        raise ValueError("LLM response did not contain any text content")
    return answer
