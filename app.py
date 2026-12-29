from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
import requests

from rag_app import DEFAULT_OLLAMA_URL, OllamaClient, answer_question, index_pdf

load_dotenv()

APP_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", APP_DIR / "data"))
OLLAMA_URL = os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)
DEFAULT_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
ollama_client = OllamaClient(OLLAMA_URL)

st.set_page_config(page_title="PDF Research Assistant", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
      .block-container { max-width: 1120px; padding-top: 2rem; }
      .hero { padding: 1.6rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#102b46,#205b69); color: white; margin-bottom: 1.2rem; }
      .hero h1 { margin: 0 0 .45rem; color: white; }
      .hero p { margin: 0; color: #d7e9ef; font-size: 1.05rem; }
      [data-testid="stChatMessage"] { border: 1px solid rgba(120,140,160,.18); }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><h1>📚 PDF Research Assistant</h1>'
    '<p>Ask questions and get answers grounded in your document, with page citations.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Configuration")
    st.caption(f"Local Ollama server: {OLLAMA_URL}")
    try:
        available_models = ollama_client.list_models()
        ollama_available = True
    except requests.RequestException as error:
        available_models = []
        ollama_available = False
        st.error(f"Cannot reach Ollama. Start Ollama and retry. Details: {error}")

    embedding_models = [model for model in available_models if "embed" in model.lower()]
    chat_models = [
        model for model in available_models
        if "embed" not in model.lower() and not model.lower().endswith("-base")
    ]
    if not embedding_models:
        st.warning("No embedding model installed. In a terminal, run: ollama pull nomic-embed-text")
    if not chat_models:
        st.warning("No chat model installed. In a terminal, run: ollama pull llama3.2:3b")

    if embedding_models:
        embedding_model = st.selectbox(
            "Local embedding model",
            embedding_models,
            index=embedding_models.index(DEFAULT_EMBEDDING_MODEL)
            if DEFAULT_EMBEDDING_MODEL in embedding_models else 0,
            help="Embeddings run on this computer; no provider credits or API token are needed.",
        )
    else:
        embedding_model = ""
    if chat_models:
        chat_model = st.selectbox(
            "Local answer model",
            chat_models,
            index=chat_models.index(DEFAULT_CHAT_MODEL) if DEFAULT_CHAT_MODEL in chat_models else 0,
            help="The model runs on this computer. llama3.2:3b is the responsive default; larger models may be much slower on CPU.",
        )
    else:
        chat_model = ""
    st.divider()
    st.caption("PDF OCR, embeddings, vector search, and answers run locally. No Hugging Face token or hosted inference credits are required.")

if not ollama_available:
    st.info("Start the Ollama service, then reload this page. Your PDF and questions are not sent to a hosted model provider.")

uploaded_pdf = st.file_uploader("Upload a searchable PDF", type=["pdf"], help="Large PDFs may take a few minutes to OCR and index the first time.")
if uploaded_pdf:
    st.write(f"**Selected document:** {uploaded_pdf.name} · {uploaded_pdf.size / (1024 * 1024):.1f} MB")

    if st.button(
        "Index PDF",
        type="primary",
        disabled=not (ollama_available and embedding_model and chat_model),
        use_container_width=True,
    ):
        progress = st.progress(0, text="Preparing document…")
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary_file:
                temporary_file.write(uploaded_pdf.getvalue())
                pdf_path = Path(temporary_file.name)
            try:
                def update_progress(stage: str, fraction: float) -> None:
                    progress.progress(fraction, text=f"{stage}: {fraction:.0%}")

                with st.spinner("Extracting page text and building the local index…"):
                    collection_name, chunk_count, reused = index_pdf(
                        pdf_path,
                        uploaded_pdf.name,
                        DATA_DIR,
                        ollama_client,
                        embedding_model=embedding_model,
                        progress_callback=update_progress,
                    )
                st.session_state["collection_name"] = collection_name
                st.session_state["document_name"] = uploaded_pdf.name
                st.session_state["chunk_count"] = chunk_count
                st.session_state["indexed_embedding_model"] = embedding_model
                progress.progress(1.0, text="Ready")
                if reused:
                    st.success(f"Existing local index loaded for **{uploaded_pdf.name}** ({chunk_count:,} chunks).")
                else:
                    st.success(f"Indexed **{uploaded_pdf.name}** locally into {chunk_count:,} searchable chunks.")
            finally:
                pdf_path.unlink(missing_ok=True)
        except ValueError as error:
            progress.empty()
            st.error(str(error))
        except requests.RequestException as error:
            progress.empty()
            st.error(f"Ollama request failed. Check that the selected model is installed and Ollama is running: {error}")
        except Exception as error:
            progress.empty()
            st.error(f"Local indexing failed: {error}")

collection_name = st.session_state.get("collection_name")
if collection_name and st.session_state.get("indexed_embedding_model") != embedding_model:
    st.warning("You changed the embedding model. Click **Index PDF** again to build a compatible index before asking questions.")
    collection_name = None
if collection_name:
    st.success(f"Active document: **{st.session_state.get('document_name', 'PDF')}** · {st.session_state.get('chunk_count', 0):,} chunks indexed")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources from the PDF"):
                    for source in message["sources"]:
                        st.markdown(f"**Page {source['page']}**")
                        st.caption(source["text"])

    question = st.chat_input("Ask something about your PDF…", disabled=not ollama_available or not chat_model)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                answer_placeholder = st.empty()
                streamed_answer: list[str] = []

                def show_answer_chunk(chunk: str) -> None:
                    streamed_answer.append(chunk)
                    answer_placeholder.markdown("".join(streamed_answer))

                with st.spinner("Searching the local index and drafting an answer…"):
                    answer, sources = answer_question(
                        question,
                        collection_name,
                        DATA_DIR,
                        ollama_client,
                        embedding_model=embedding_model,
                        chat_model=chat_model,
                        on_answer_chunk=show_answer_chunk,
                    )
                answer_placeholder.markdown(answer)
                source_data = [{"page": source.page, "text": source.text} for source in sources]
                if source_data:
                    with st.expander("Sources from the PDF"):
                        for source in source_data:
                            st.markdown(f"**Page {source['page']}**")
                            st.caption(source["text"])
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": source_data})
            except ValueError as error:
                st.error(str(error))
            except requests.RequestException as error:
                st.error(f"Ollama request failed. Check that the selected models are installed and Ollama is running: {error}")
            except Exception as error:
                st.error(f"Could not answer locally: {error}")
else:
    st.markdown("### Get started")
    st.markdown("1. Make sure Ollama is running and the local models are installed.\n2. Upload your PDF and select **Index PDF**.\n3. Ask a question; answers include page references.")
