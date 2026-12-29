# PDF Research Assistant (RAG)

A local Streamlit app for asking questions about large PDFs. It extracts text with PyMuPDF (and OCRs scanned pages with local Tesseract), splits it into overlapping chunks, creates embeddings and answers with local Ollama models, and stores vectors and page metadata in Chroma. Documents, questions, embeddings, and answers stay on your machine.

See [Technical Documentation and Engineering Notes](docs/TECHNICAL_NOTES.md) for the architecture/data flow, chunking and retrieval strategies, embedding/model choices, trade-offs, limitations, and experienced-engineer review questions with answers.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running
- A local embedding model and chat model pulled into Ollama
- A PDF. Image-only/scanned pages are OCRed locally with Tesseract.
- Tesseract OCR installed on your system for scanned PDFs (`sudo apt install tesseract-ocr` on Ubuntu/Debian).

## Setup

1. Make sure Ollama is running. On Linux, start its service with `ollama serve` if it is not already running.
2. Pull the local models: `ollama pull nomic-embed-text` and `ollama pull llama3.2:3b`.
3. Create and activate a virtual environment, then install dependencies with `pip install -r requirements.txt`.
4. Optionally copy `.env.example` to `.env` to set the Ollama URL or model defaults. No API key is needed.
5. Start the app with `streamlit run app.py`.
6. Upload a PDF, click **Index PDF**, then ask questions in the chat.

The first indexing pass may take a while for a 1000-page document, especially when OCR is required. Identical PDFs reuse their existing index. The vector database and manifests are saved under `data/` by default; set `RAG_DATA_DIR` to change this location. The `data/` directory is ignored by Git.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama API address |
| `OLLAMA_CHAT_MODEL` | `llama3.2:3b` | Default local answer model; select any installed chat model in the app |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text:latest` | Default local embedding model; select any installed embedding model in the app |
| `RAG_DATA_DIR` | `./data` | Local persistent database directory |

## Notes for large or scanned PDFs

- Chunks are page-aware and overlapping; citations use original 1-based PDF page numbers.
- Retrieval combines vector similarity with keyword ranking, which helps find exact names and phrases in imperfect OCR text.
- Inference runs locally through Ollama: no Hugging Face token, hosted inference credits, or per-request API charge is required. Downloading models uses disk space, and inference uses your computer's memory and CPU/GPU.
- The app lists installed Ollama models in its sidebar. It selects `nomic-embed-text:latest` and `llama3.2:3b` by default. Smaller chat models use less memory but may give less capable answers.
- Indexes are isolated by PDF and embedding model. If you switch embedding models, click **Index PDF** again before asking questions; vectors from different models are not interchangeable.
- Scanned/image-only pages are recognized locally using Tesseract at 150 DPI; native selectable text is used directly when available. OCR can take substantially longer than indexing text-based PDFs.
- The current starter build indexes one active PDF in the current Streamlit session at a time; each document's index remains stored locally and is reused when uploaded again.

## Tests

Run `pytest` from the project directory.
