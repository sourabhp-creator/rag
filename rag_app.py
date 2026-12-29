"""PDF ingestion, chunking, vector search, and grounded answer generation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin

import chromadb
import pymupdf
import requests

ProgressCallback = Callable[[str, float], None]
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaClient:
    """Small client for local Ollama embedding and chat endpoints."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout: int = 600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[str]:
        response = requests.get(urljoin(f"{self.base_url}/", "api/tags"), timeout=10)
        response.raise_for_status()
        return [model["name"] for model in response.json().get("models", [])]

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        response = requests.post(
            urljoin(f"{self.base_url}/", "api/embed"),
            json={"model": model, "input": texts},
            timeout=self.timeout,
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings", [])
        if len(vectors) != len(texts):
            raise ValueError(f"Ollama returned {len(vectors)} vectors for {len(texts)} texts.")
        return [[float(value) for value in vector] for vector in vectors]

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        on_chunk: Callable[[str], None] | None = None,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "stream": on_chunk is not None,
            "options": {"temperature": 0},
        }
        if on_chunk is None:
            response = requests.post(
                urljoin(f"{self.base_url}/", "api/chat"),
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "")

        chunks: list[str] = []
        with requests.post(
            urljoin(f"{self.base_url}/", "api/chat"),
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                content = json.loads(line).get("message", {}).get("content", "")
                if content:
                    chunks.append(content)
                    on_chunk(content)
        return "".join(chunks)


@dataclass(frozen=True)
class TextChunk:
    page: int
    index: int
    text: str


@dataclass(frozen=True)
class RetrievedSource:
    page: int
    text: str
    distance: float | None = None


@dataclass(frozen=True)
class LexicalDocument:
    id: str
    page: int
    text: str
    length: int


@dataclass(frozen=True)
class LexicalIndex:
    documents: tuple[LexicalDocument, ...]
    postings: dict[str, tuple[tuple[int, int], ...]]
    average_length: float
    id_to_position: dict[str, int]


def chunk_text(text: str, chunk_size: int = 1800, overlap: int = 250) -> list[str]:
    """Split text into overlapping character chunks without dropping content."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_pdf_pages(
    pdf_path: str | Path,
    progress_callback: ProgressCallback | None = None,
) -> list[tuple[int, str]]:
    """Extract selectable text and OCR image-only pages using local Tesseract."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as document:
        page_count = len(document)
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if not text:
                try:
                    text_page = page.get_textpage_ocr(language="eng", dpi=150, full=True)
                    text = page.get_text(textpage=text_page).strip()
                except Exception as error:
                    raise ValueError(
                        "This PDF contains scanned pages and needs OCR. Install Tesseract OCR "
                        "(for example, `sudo apt install tesseract-ocr` on Ubuntu), then try again."
                    ) from error
            if text:
                pages.append((page_number, text))
            if progress_callback:
                progress_callback("Extracting text / OCR from PDF pages", 0.35 * page_number / page_count)
    if not pages:
        raise ValueError("No readable text was found in this PDF, even after OCR.")
    return pages


def make_chunks(pages: list[tuple[int, str]], chunk_size: int = 1800, overlap: int = 250) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page_number, text in pages:
        for index, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            chunks.append(TextChunk(page=page_number, index=index, text=piece))
    return chunks


def file_fingerprint(pdf_path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(pdf_path).open("rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_path(storage_path: Path, fingerprint: str) -> Path:
    return storage_path / "manifests" / f"{fingerprint}.json"


def _lexical_index_path(storage_path: Path, collection_name: str) -> Path:
    return storage_path / "lexical" / f"{collection_name}.json"


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "me", "of",
    "on", "or", "that", "the", "their", "them", "there", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "with",
}


def _tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"\w+", text.lower()) if token not in _STOP_WORDS]


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Score lexical overlap to complement semantic search, especially for names/dates."""
    records = [(str(index), 0, document) for index, document in enumerate(documents)]
    index = _build_lexical_index(records)
    scores = _score_lexical_index(query, index)
    return [scores.get(str(document_index), 0.0) for document_index in range(len(documents))]


def _build_lexical_index(records: list[tuple[str, int, str]]) -> LexicalIndex:
    documents: list[LexicalDocument] = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    total_length = 0
    for position, (record_id, page, text) in enumerate(records):
        term_frequencies = Counter(_tokenize(text))
        document_length = sum(term_frequencies.values())
        documents.append(LexicalDocument(record_id, page, text, document_length))
        total_length += document_length
        for term, frequency in term_frequencies.items():
            postings[term].append((position, frequency))

    return LexicalIndex(
        documents=tuple(documents),
        postings={term: tuple(entries) for term, entries in postings.items()},
        average_length=total_length / len(documents) if documents else 1.0,
        id_to_position={document.id: position for position, document in enumerate(documents)},
    )


def _score_lexical_index(query: str, index: LexicalIndex) -> dict[str, float]:
    query_terms = _tokenize(query)
    document_count = len(index.documents)
    if not query_terms or not document_count:
        return {}

    scores: dict[str, float] = defaultdict(float)
    for term in query_terms:
        term_postings = index.postings.get(term, ())
        document_frequency = len(term_postings)
        if not document_frequency:
            continue
        inverse_frequency = math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        for position, frequency in term_postings:
            document = index.documents[position]
            length_norm = 1.2 * (0.25 + 0.75 * document.length / (index.average_length or 1.0))
            scores[document.id] += inverse_frequency * frequency * 2.2 / (frequency + length_norm)
    return dict(scores)


def _save_lexical_index(index_path: Path, index: LexicalIndex) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "documents": [
                    {"id": document.id, "page": document.page, "text": document.text, "length": document.length}
                    for document in index.documents
                ],
                "postings": {term: entries for term, entries in index.postings.items()},
                "average_length": index.average_length,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    temporary_path.replace(index_path)


@lru_cache(maxsize=1)
def _load_lexical_index_cached(index_path: str, modified_ns: int, size: int) -> LexicalIndex:
    del modified_ns, size  # These values invalidate the cache when the file changes.
    serialized = json.loads(Path(index_path).read_text(encoding="utf-8"))
    documents = tuple(
        LexicalDocument(item["id"], int(item["page"]), item["text"], int(item["length"]))
        for item in serialized["documents"]
    )
    return LexicalIndex(
        documents=documents,
        postings={
            term: tuple((int(position), int(frequency)) for position, frequency in entries)
            for term, entries in serialized["postings"].items()
        },
        average_length=float(serialized["average_length"]),
        id_to_position={document.id: position for position, document in enumerate(documents)},
    )


def _get_lexical_index(collection, storage_path: Path, collection_name: str) -> LexicalIndex:
    index_path = _lexical_index_path(storage_path, collection_name)
    if index_path.exists():
        try:
            stat = index_path.stat()
            return _load_lexical_index_cached(str(index_path), stat.st_mtime_ns, stat.st_size)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            index_path.unlink(missing_ok=True)

    records = collection.get(include=["documents", "metadatas"])
    texts = records["documents"] or []
    metadatas = records["metadatas"] or []
    index = _build_lexical_index(
        [
            (record_id, int(metadata["page"]), text)
            for record_id, metadata, text in zip(records["ids"], metadatas, texts)
        ]
    )
    _save_lexical_index(index_path, index)
    stat = index_path.stat()
    return _load_lexical_index_cached(str(index_path), stat.st_mtime_ns, stat.st_size)


def _embed_texts(client: OllamaClient, texts: list[str], model: str) -> list[list[float]]:
    """Request vectors from a locally running Ollama embedding model."""
    vectors = client.embed(texts, model)
    if len(vectors) != len(texts):
        raise ValueError(f"Ollama returned {len(vectors)} vectors for {len(texts)} texts.")
    return vectors


def index_pdf(
    pdf_path: str | Path,
    display_name: str,
    storage_path: str | Path,
    client: OllamaClient,
    embedding_model: str = "nomic-embed-text:latest",
    progress_callback: ProgressCallback | None = None,
) -> tuple[str, int, bool]:
    """Embed and persist a PDF. Returns (collection, chunk count, reused_index)."""
    storage = Path(storage_path)
    storage.mkdir(parents=True, exist_ok=True)
    fingerprint = file_fingerprint(pdf_path)
    index_key = hashlib.sha256(f"{fingerprint}:{embedding_model}".encode("utf-8")).hexdigest()
    collection_name = f"pdf_{index_key[:32]}"
    manifest_path = _manifest_path(storage, index_key)
    db = chromadb.PersistentClient(path=str(storage / "chroma"))

    try:
        collection = db.get_collection(collection_name)
    except Exception:
        collection = None
    if collection is not None and collection.count() > 0:
        return collection_name, collection.count(), True
    if manifest_path.exists():
        manifest_path.unlink(missing_ok=True)

    # Remove incomplete data left by an interrupted earlier indexing attempt.
    try:
        db.delete_collection(collection_name)
    except Exception:
        pass
    _lexical_index_path(storage, collection_name).unlink(missing_ok=True)
    _load_lexical_index_cached.cache_clear()
    collection = db.create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    pages = extract_pdf_pages(pdf_path, progress_callback)
    chunks = make_chunks(pages)
    if not chunks:
        raise ValueError("The PDF did not contain any text to index.")

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embeddings = _embed_texts(client, [chunk.text for chunk in batch], embedding_model)
        collection.add(
            ids=[f"p{chunk.page}_c{chunk.index}" for chunk in batch],
            embeddings=embeddings,
            documents=[chunk.text for chunk in batch],
            metadatas=[{"page": chunk.page, "filename": display_name} for chunk in batch],
        )
        if progress_callback:
            progress_callback(
                "Embedding and saving PDF chunks",
                0.35 + 0.65 * min((start + len(batch)) / len(chunks), 1.0),
            )

    lexical_index = _build_lexical_index(
        [(f"p{chunk.page}_c{chunk.index}", chunk.page, chunk.text) for chunk in chunks]
    )
    _save_lexical_index(_lexical_index_path(storage, collection_name), lexical_index)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".tmp")
    temporary_manifest.write_text(
        json.dumps({"filename": display_name, "chunks": len(chunks), "collection": collection_name}),
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return collection_name, len(chunks), False


def answer_question(
    question: str,
    collection_name: str,
    storage_path: str | Path,
    client: OllamaClient,
    embedding_model: str = "nomic-embed-text:latest",
    chat_model: str = "llama3.2:3b",
    top_k: int = 6,
    on_answer_chunk: Callable[[str], None] | None = None,
) -> tuple[str, list[RetrievedSource]]:
    """Retrieve relevant chunks and generate an answer grounded in those chunks."""
    storage = Path(storage_path)
    db = chromadb.PersistentClient(path=str(storage / "chroma"))
    collection = db.get_collection(collection_name)
    if collection.count() == 0:
        raise ValueError("This PDF has no indexed text. Please index it again.")

    embedding = _embed_texts(client, [question], embedding_model)[0]
    semantic_result = collection.query(
        query_embeddings=[embedding],
        n_results=min(max(top_k * 5, 30), collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    lexical_index = _get_lexical_index(collection, storage, collection_name)
    lexical_scores = _score_lexical_index(question, lexical_index)
    lexical_order = sorted(lexical_scores, key=lexical_scores.get, reverse=True)
    lexical_ranks = {record_id: rank for rank, record_id in enumerate(lexical_order, start=1)}

    semantic_ids = semantic_result["ids"][0] or []
    semantic_distances = semantic_result["distances"][0] or []
    semantic_ranks = {record_id: rank for rank, record_id in enumerate(semantic_ids, start=1)}
    semantic_distance_by_id = dict(zip(semantic_ids, semantic_distances))
    candidate_ids = set(semantic_ids) | set(lexical_order[: max(top_k * 5, 30)])
    ranked_ids = sorted(
        candidate_ids,
        key=lambda record_id: (
            1.0 / (60 + semantic_ranks[record_id]) if record_id in semantic_ranks else 0.0
        ) + (
            1.5 / (60 + lexical_ranks[record_id]) if lexical_scores.get(record_id, 0.0) > 0 else 0.0
        ),
        reverse=True,
    )[:top_k]
    sources = [
        RetrievedSource(
            page=lexical_index.documents[lexical_index.id_to_position[record_id]].page,
            text=lexical_index.documents[lexical_index.id_to_position[record_id]].text,
            distance=float(semantic_distance_by_id[record_id]) if record_id in semantic_distance_by_id else None,
        )
        for record_id in ranked_ids
    ]
    context = "\n\n".join(
        f"[Source {index} | Page {source.page}]\n{source.text}"
        for index, source in enumerate(sources, start=1)
    )
    answer = client.chat(
        model=chat_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied PDF excerpts. "
                    "If the excerpts do not contain the answer, say that you could not find it in the PDF. "
                    "Cite supporting page numbers in the form [Page 12]. Do not invent citations or facts."
                ),
            },
            {"role": "user", "content": f"Question: {question}\n\nPDF excerpts:\n{context}"},
        ],
        on_chunk=on_answer_chunk,
    )
    answer = answer or "I couldn't generate an answer from the retrieved excerpts."
    return answer, sources
