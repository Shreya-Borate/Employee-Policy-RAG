"""Load readable PDF pages as LangChain Core documents."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf_document(file_path: str) -> list[Document]:
    """Load each readable page of a PDF into a LangChain ``Document``.

    Args:
        file_path: Path to the PDF file.

    Returns:
        One ``Document`` per PDF page, with the source path and 1-based page
        number in its metadata.

    Raises:
        FileNotFoundError: If ``file_path`` does not point to a file.
        ValueError: If the PDF is invalid, encrypted, empty, or contains no
            extractable text (as with a scanned image-only PDF).
    """
    pdf_path = Path(file_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file does not exist: {file_path}")

    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            raise ValueError(f"PDF is encrypted and cannot be read: {file_path}")

        documents: list[Document] = []
        has_readable_text = False
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                has_readable_text = True
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={"source": file_path, "page": page_number},
                )
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read a valid PDF file: {file_path}") from exc

    if not documents:
        raise ValueError(f"PDF contains no pages: {file_path}")
    if not has_readable_text:
        raise ValueError(
            f"PDF contains no extractable text (it may be empty or scanned): {file_path}"
        )

    return documents
