# Employee Policy RAG

End-to-end Retrieval-Augmented Generation (RAG) pipeline that answers employee
policy questions from PDF documents, with cited sources (file + page).

## Pipeline

PDF loader → recursive text splitter (500 / 50) → MiniLM-L6-v2 embeddings →
Chroma vector store → top-3 retrieval → Groq LLM with a grounded prompt.
If the answer is not in the document, the assistant says so instead of guessing.

## Tech stack

LangChain · ChromaDB · sentence-transformers · Groq · Streamlit · pytest

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env            # then set GROQ_API_KEY and GROQ_MODEL
```

## Usage

```bash
python ingest.py                # index documents/sample.pdf into chroma_db/
streamlit run app.py            # web UI
python main.py                  # or ask questions from the terminal
pytest                          # run tests
```

In the web UI, pick a PDF from `documents/` (or upload one) and click
**Process and Index PDF**, then ask questions. Each answer shows source chips
and an expandable view of the retrieved context.

## Project structure

```
app.py            Streamlit UI
ui_styles.py      UI styling (CSS + HTML helpers)
ingest.py         PDF -> chunks -> embeddings -> Chroma
main.py           CLI chat
src/              Pipeline modules (loader, splitter, embeddings, retriever, prompt, LLM, ...)
documents/        Source PDFs (sample.pdf is a dummy policy document)
tests/            Automated tests and a manual testing checklist
```

## Notes

`.env` and `chroma_db/` are git-ignored. Never commit your API key.
