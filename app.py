"""Streamlit UI for indexing PDFs and asking grounded questions.

Run with:  streamlit run app.py
"""

import hashlib
import time
from collections import Counter
from pathlib import Path

import streamlit as st

import ui_styles
from ingest import run_ingestion
from src.rag_pipeline import UNAVAILABLE_ANSWER, run_rag_pipeline
from src.vector_store import COLLECTION_NAME, PERSIST_DIRECTORY


PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = PROJECT_DIR / "documents"
UPLOADS_DIR = DOCUMENTS_DIR / "uploads"

EXAMPLE_QUESTIONS = [
    "Summarize the main topics of the document",
    "What are the key definitions mentioned?",
    "List any important numbers or dates",
]

st.set_page_config(page_title="DocuMind · PDF Q&A", page_icon="📄", layout="wide")
ui_styles.inject_css()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _save_uploaded_pdf(upload_name: str, file_bytes: bytes) -> Path:
    """Save a PDF under a content-stable path for idempotent ingestion."""
    digest = hashlib.sha256(file_bytes).hexdigest()

    # Reuse an identical source already on disk so deterministic chunk IDs
    # prevent duplicate Chroma records.
    if DOCUMENTS_DIR.exists():
        for existing_pdf in DOCUMENTS_DIR.glob("*.pdf"):
            if existing_pdf.is_file():
                if hashlib.sha256(existing_pdf.read_bytes()).hexdigest() == digest:
                    return existing_pdf

    safe_name = Path(upload_name).name
    if not safe_name.lower().endswith(".pdf"):
        safe_name = f"{safe_name}.pdf"
    destination = UPLOADS_DIR / digest / safe_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(file_bytes)
    return destination


def _short_name(source) -> str:
    return Path(source).name if source else "Unknown source"


def _project_pdfs() -> list[Path]:
    """PDFs already sitting in documents/ (top level first, then uploads/)."""
    if not DOCUMENTS_DIR.exists():
        return []
    top = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    uploaded = sorted(UPLOADS_DIR.glob("*/*.pdf")) if UPLOADS_DIR.exists() else []
    return top + uploaded


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:,.0f} KB"
    return f"{num_bytes / (1024 * 1024):,.1f} MB"


@st.cache_data(show_spinner=False)
def _indexed_documents(version: int) -> dict:
    """Return {document name: chunk count} from Chroma. `version` busts the cache."""
    if not Path(PERSIST_DIRECTORY).exists():
        return {}
    try:
        from langchain_chroma import Chroma

        store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=PERSIST_DIRECTORY,
            create_collection_if_not_exists=False,
        )
        metadatas = store.get(include=["metadatas"]).get("metadatas") or []
    except Exception:
        return {}
    return dict(Counter(_short_name((m or {}).get("source")) for m in metadatas))


def _ask(question: str) -> dict:
    """Run the RAG pipeline and return a chat message dict (never raises)."""
    started = time.perf_counter()
    try:
        result = run_rag_pipeline(question)
    except Exception:
        return {
            "role": "assistant",
            "error": "Something went wrong while generating the answer. "
                     "Please check your API key and connection, then try again.",
        }
    answered = result["answer"].strip() != UNAVAILABLE_ANSWER
    return {
        "role": "assistant",
        "content": result["answer"],
        "sources": [(_short_name(s.get("source")), s.get("page", "?")) for s in result["sources"]]
        if answered else [],
        "chunks": [
            (_short_name(d.metadata.get("source")), d.metadata.get("page", "?"), d.page_content)
            for d in result["retrieved_documents"]
        ],
        "latency": time.perf_counter() - started,
    }


def _render_assistant(message: dict) -> None:
    if message.get("error"):
        st.error(message["error"])
        return
    st.markdown(message["content"])
    ui_styles.source_chips(message.get("sources", []))
    st.caption(f"🧩 {len(message.get('chunks', []))} chunks retrieved · ⏱ {message['latency']:.1f}s")
    if message.get("chunks"):
        with st.expander("View retrieved context"):
            for i, (name, page, text) in enumerate(message["chunks"], 1):
                ui_styles.chunk_card(i, name, page, text)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("index_version", 0)
ss.setdefault("pending", None)

documents = _indexed_documents(ss.index_version)
has_index = bool(documents)

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("📚 Your document")
    ui_styles.status_badge(list(documents))

    # PDFs already in the project's documents/ folder: no upload needed.
    project_pdfs = _project_pdfs()
    selected_pdf = None
    if project_pdfs:
        selected_pdf = st.selectbox(
            "PDF in project", project_pdfs, format_func=lambda p: p.name,
        )
        st.caption(f"📄 **{selected_pdf.name}** · {_format_size(selected_pdf.stat().st_size)}")
        if selected_pdf.name in documents:
            st.caption("✅ Already indexed — just ask your question.")

    # Optional: add a brand-new PDF.
    with st.expander("➕ Upload a different PDF", expanded=not project_pdfs):
        uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded_pdf is not None:
            st.caption(f"📄 **{Path(uploaded_pdf.name).name}** · {_format_size(uploaded_pdf.size)}")

    if uploaded_pdf is not None:
        pdf_name, pdf_source = Path(uploaded_pdf.name).name, "upload"
    elif selected_pdf is not None:
        pdf_name, pdf_source = selected_pdf.name, "project"
    else:
        pdf_name = pdf_source = None

    if st.button("Process and Index PDF", type="primary", use_container_width=True,
                 disabled=pdf_name is None):
        try:
            if pdf_source == "upload":
                pdf_bytes = uploaded_pdf.getvalue()
                if not pdf_bytes:
                    raise ValueError("empty file")
                pdf_path = _save_uploaded_pdf(uploaded_pdf.name, pdf_bytes)
            else:
                pdf_path = selected_pdf
            with st.status(f"Indexing {pdf_name}…", expanded=True) as status:
                st.write("📖 Reading pages → ✂️ splitting text → 🧬 embedding → 💾 storing")
                started = time.perf_counter()
                run_ingestion(pdf_path)
                status.update(label=f"Indexed in {time.perf_counter() - started:.1f}s",
                              state="complete", expanded=False)
            ss.index_version += 1
            st.toast(f"{pdf_name} indexed — ready for questions", icon="✅")
            st.rerun()
        except Exception:
            st.error("Could not process this PDF. Make sure it is a valid, non-empty "
                     "PDF with selectable text, then try again.")

    if documents:
        st.caption(f"🧩 {sum(documents.values()):,} chunks stored across {len(documents)} document(s)")

    st.divider()
    if st.button("🗑 Clear chat", use_container_width=True, disabled=not ss.messages):
        ss.messages = []  # chat history only; the vector database is untouched
        st.rerun()

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
ui_styles.hero()

if not has_index:
    st.warning("No document is indexed yet. Pick a PDF in the sidebar and click "
               "**Process and Index PDF** to start asking questions.")

if not ss.messages:
    st.markdown("##### Try an example question")
    for col, example in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        if col.button(example, use_container_width=True, disabled=not has_index):
            ss.pending = example
            st.rerun()

for message in ss.messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🤖"):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            _render_assistant(message)

typed = st.chat_input("Ask a question about your document…", disabled=not has_index)
question = typed or ss.pending
ss.pending = None
if question:
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching document..."):
            reply = _ask(question)
        _render_assistant(reply)
    ss.messages.append(reply)
