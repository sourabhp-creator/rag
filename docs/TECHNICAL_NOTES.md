# RAG Project — Technical Documentation and Engineering Notes

## 1. Project summary

This application lets a user upload a PDF, build a persistent local search index, and ask questions answered from retrieved passages. It is a **retrieval-augmented generation (RAG)** system: the PDF is not used to fine-tune the language model. Instead, relevant passages are retrieved for each question and supplied to the model as context.

The current stack runs the document processing and models locally:

| Concern | Implementation |
| --- | --- |
| UI | Streamlit (`app.py`) |
| PDF extraction | PyMuPDF (`pymupdf`) |
| OCR fallback for image-only pages | Tesseract invoked through PyMuPDF at 150 DPI |
| Embedding model | Ollama `nomic-embed-text:latest` by default |
| Chat model | Ollama `llama3.2:3b` by default |
| Vector database | Persistent local ChromaDB, cosine distance |
| Ollama integration | Local HTTP API: `/api/tags`, `/api/embed`, `/api/chat` |
| Local index location | `data/chroma/`; manifests in `data/manifests/` |

No Hugging Face Inference Provider or API key is used by the current code. Model downloads require disk space; model inference uses local CPU/GPU and memory. If `OLLAMA_URL` points to a different machine, document text and questions will be sent to that Ollama server.

## 2. End-to-end data flow

```text
PDF upload
   │
   ├─ SHA-256 fingerprint ──> find matching PDF + embedding-model index
   │                           └─ reuse populated collection when found
   │
   └─ PyMuPDF per-page extraction
         ├─ selectable text exists: use it
         └─ no selectable text: OCR that page with Tesseract (English, 150 DPI)
                │
                └─ normalize whitespace and split each page into chunks
                        │
                        └─ Ollama /api/embed (batches of 64)
                                │
                                └─ Chroma collection.add(text, vector, page metadata)

Question
   │
   ├─ embed question with the SAME embedding model
   ├─ Chroma semantic nearest-neighbor search (up to 30 candidates)
        ├─ lexical BM25-style scoring from a persisted inverted index
   ├─ weighted reciprocal-rank fusion; return top 6 by default
   └─ Ollama chat with instructions + question + retrieved page excerpts
          └─ answer rendered with page citations and expandable source excerpts
```

A PDF is fingerprinted by its file bytes. The collection key additionally includes the embedding model name. Consequently, the same PDF indexed with a different embedding model gets a different collection. This avoids comparing vectors from incompatible embedding spaces. A populated matching collection can be reused without re-OCR or re-embedding.

## 3. PDF extraction and OCR

`extract_pdf_pages()` in `rag_app.py` opens the PDF and processes pages in order. It first asks PyMuPDF for selectable text. If that page yields no text, the page is OCRed locally using English Tesseract at 150 DPI. Only pages with non-empty extracted/OCR text are retained, but their original **1-based PDF page numbers** are preserved in metadata.

This works for mixed PDFs as well as fully scanned PDFs. The supplied Mughal Empire PDF was scanned/image-based, so it requires OCR across its pages. OCR time depends on page count, image resolution, and CPU. OCR mistakes can affect both retrieval and answer quality, especially for names, dates, and old/ornate typography. The app does not currently deskew, denoise, detect language, preserve page layout, or extract tables as structured data.

## 4. Chunking strategy

Chunking is implemented by `chunk_text()` and `make_chunks()`:

- **Page-aware:** each PDF page is chunked separately; a chunk never crosses a page boundary.
- **Character-based:** maximum target size is **1,800 characters**, not tokens.
- **Overlap:** adjacent chunks from the same page overlap by **250 characters** to reduce loss of context at boundaries.
- **Whitespace normalization:** runs of whitespace become one space and leading/trailing whitespace is removed before splitting.
- **Boundary selection:** if a chunk is not at the end of the page, the splitter tries to end at the last space in the second half of its target range; otherwise it cuts at the target character limit.
- **Metadata:** each chunk carries `page`, a per-page chunk index for its ID, and the uploaded filename.

The effective step is approximately $1800 - 250 = 1550$ characters, subject to word-boundary adjustment. Character length is only an approximation of tokenizer length: 1,800 characters may represent different token counts for different languages and OCR content.

### Why this baseline?

Page-scoped chunks make page citations straightforward and keep chunks bounded. Overlap helps when a definition or sentence is split near a boundary. This is a practical baseline for a scanned book, not a universal optimum. For manuals or reports with meaningful headings, a production version could use layout/heading-aware splitting, semantic splitting, or a token-aware splitter, while preserving source page spans.

### Trade-offs to know

- Smaller chunks are more precise and cheaper to pass to the chat model, but can lose surrounding context and create more vectors.
- Larger chunks preserve more context and reduce vector count, but can dilute retrieval relevance and use a longer prompt.
- More overlap reduces boundary misses but duplicates content, increasing embedding/storage cost and sometimes returning near-duplicate passages.
- Page-per-chunk limits can make very short pages produce tiny chunks; long pages produce multiple chunks.

## 5. Embeddings and vector storage

### Current embedding model

The default is **`nomic-embed-text:latest`**, served by local Ollama. It maps each text chunk and each user question into a dense numeric vector. The question vector and stored passage vectors must be created by the same model/version so they occupy a compatible vector space. Do not mix vectors from different embedding models in one collection.

The embedding response is obtained from Ollama's `/api/embed` endpoint. Indexing sends chunk texts in batches of 64 and checks that one vector is returned per input. The embedding model identifier participates in the collection key.

### Chroma configuration

- Chroma is opened as a persistent local database at `data/chroma/` by default.
- Each PDF/model combination is stored in its own collection.
- Each record stores the vector, original text chunk, ID, and metadata (`page`, `filename`).
- The collection is configured with `{"hnsw:space": "cosine"}`.
- The HNSW approximate-nearest-neighbor index supports efficient vector similarity search as the chunk collection grows.

Cosine distance is based on vector direction rather than raw vector magnitude. Chroma's returned `distance` is a distance measure (lower is closer), not a probability or a calibrated confidence score.

### Why not train or fine-tune an embedding model?

A pretrained embedding model is a suitable baseline for a single-document search application. Fine-tuning requires representative labeled query/passage examples, a training/evaluation workflow, and enough evidence that a different model improves retrieval. Improving extraction, OCR, chunking, and retrieval ranking is usually a more direct first step.

## 6. Retrieval strategy: semantic + lexical hybrid

`answer_question()` runs two retrieval paths because semantic search and exact-term search have complementary strengths.

1. **Semantic search:** embed the question, then ask Chroma for up to `max(top_k × 5, 30)` nearest candidates, capped by collection size. This finds passages with related meaning even when they use different wording.
2. **Lexical scoring:** indexing creates a persisted inverted index of term postings, term frequencies, chunk lengths, page numbers, and chunk text. Each question tokenizes only the query and visits postings for those query terms rather than loading and retokenizing every Chroma record. The BM25-style formula uses fixed constants $k_1=1.2$ and $b=0.75$, with inverse document frequency. This is useful for exact names, dates, and terminology, including when OCR made dense-vector rankings less reliable.
3. **Candidate union and fusion:** semantic and lexical candidate IDs are combined. The current weighted reciprocal-rank score is:

$$
S(d) = \frac{1}{60 + r_{semantic}(d)} + \frac{1.5}{60 + r_{lexical}(d)}
$$

A missing rank contributes zero; lexical score contributes only when the chunk has a positive lexical match. The constant 60 dampens the effect of rank differences. The lexical channel currently has 1.5× rank weight. The top `top_k` fused chunks (default 6) are sent to the chat model.

### Retrieval limitations

- Existing Chroma indexes without a sidecar lexical index are upgraded on their first query by reading their chunks once and writing `data/lexical/<collection>.json`; subsequent questions reuse the on-disk index and an in-process cache. The first question after upgrading may therefore still have a one-time lexical-index build cost.
- The compact lexical sidecar stores extracted chunk text as well as postings, so the local `data/` directory contains another copy of indexed document text. Protect it with the same filesystem and backup controls as Chroma storage.
- BM25 scoring still visits every posting for the terms present in a query. This avoids repeated full-corpus tokenization but can still be substantial for extremely common terms or very large multi-document corpora; a dedicated search service may be preferable at that scale.
- Stop-word removal and tokenization are simple English-oriented rules; stemming, multilingual support, and OCR spelling correction are not implemented.
- Rank-fusion weights and candidate counts are defaults, not values learned from an evaluation dataset.
- There is no reranker, query expansion, multi-query retrieval, metadata filtering UI, or explicit deduplication by page.
- The system has no calibrated “I am confident” threshold. Similarity distance alone should not be interpreted as confidence.

## 7. Answer generation and citations

The retrieved excerpts, page labels, and question are sent to the selected local Ollama chat model through `/api/chat`. The system prompt instructs the model to answer only from the excerpts, say when evidence is not present, and cite pages in the form `[Page N]`. Temperature is set to zero for more repeatable answers. Ollama's streamed response is rendered incrementally, reducing the time before users see the first answer text; streaming improves perceived responsiveness but does not reduce total model-generation work. The UI also shows expandable original excerpts with page numbers.

**Important distinction:** citations are requested through prompting, then displayed as model-generated text; the app does not currently parse and validate each citation against retrieved source pages. The expandable excerpts are the evidence to inspect. A production system should validate citations or return structured source IDs/page numbers separately from generated prose.

The local default chat model is **`llama3.2:3b`**. A 3B model can run locally with less memory than a larger model, but it may miss evidence, summarize poorly, or hallucinate despite grounding instructions. Better model quality typically costs more local compute and latency. This computer's earlier smoke test showed the 3B model returned an answer; the 8B default was too slow to finish loading in that test environment.

## 8. Persistence, identity, and session behavior

- PDF identity is SHA-256 of the uploaded file contents; renaming an identical PDF does not create a new content fingerprint.
- The embedding model name is combined with the fingerprint to derive the collection name.
- A populated matching collection is reused. An empty/incomplete collection is deleted and rebuilt.
- A JSON manifest is written after successful indexing under `data/manifests/`.
- Chroma and manifests are ignored by Git (`data/`); back them up separately if they matter.
- Streamlit keeps the active collection and chat history in session state. After restarting the app/session, upload the same PDF and click **Index PDF** to reattach/reuse its existing collection.
- The UI is built for one active PDF per Streamlit session at a time.

If a model's underlying weights change but the model ID remains unchanged, the fingerprint key cannot detect that change. For strict reproducibility, record model digests/version metadata and reindex when changing model revisions.

## 9. Configuration and operation

Settings are read from `.env` by `app.py`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API base URL |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text:latest` | Initial embedding model choice |
| `OLLAMA_CHAT_MODEL` | `llama3.2:3b` | Initial chat model choice |
| `RAG_DATA_DIR` | `./data` | Chroma and manifest root |

The sidebar lists models installed in Ollama and allows choosing an embedding model and chat model. At least one embedding model and one chat model must be installed. If the embedding selection changes after indexing, the app warns and requires reindexing before chat.

For this environment, the local models were `nomic-embed-text:latest` and `llama3.2:3b`. If missing on another machine, install Ollama and pull them with `ollama pull nomic-embed-text` and `ollama pull llama3.2:3b`. No Hugging Face API token is needed for the current local flow.

## 10. Privacy, security, and cost

With the default local Ollama URL, PDF text, embeddings, questions, and generated answers are processed locally. There are no hosted inference credits or per-request model charges. Costs are local resources: model disk usage, CPU/GPU time, memory, and OCR time.

Keep `.env` private and do not commit credentials if any are added for other services. Ollama's local API does not provide app-level user authentication in this project. Do not expose its port publicly without adding network controls and authentication. Changing `OLLAMA_URL` to a remote server sends prompts/text to that server. Chroma's local directory also contains extracted text, so protect and back up `data/` appropriately.

## 11. Known limitations and next improvements

1. **OCR quality and long ingestion:** add OCR progress, retry/resume/checkpointing, image preprocessing, language selection, and OCR quality checks.
2. **Indexing scalability:** the lexical postings are persisted locally; further work could compact the sidecar, batch embeddings by model limits, and add resumable ingestion.
3. **Retrieval quality:** build a representative question/answer set; measure Recall@k, MRR/nDCG, groundedness, citation correctness, and latency; tune chunking, top-k, fusion weights, and consider a cross-encoder reranker.
4. **Citation correctness:** return structured cited source IDs and validate them against retrieved chunks instead of trusting free-form page references.
5. **Session/document handling:** persist a document catalog so users can select an existing indexed PDF without re-uploading it; support multiple simultaneous documents and filtering.
6. **Prompt-injection resilience:** treat retrieved document text as untrusted data; add explicit delimiting and tests so instructions embedded in a PDF cannot override the system policy.
7. **Operational robustness:** handle corrupt PDFs, empty pages, model unloads/timeouts, interrupted Chroma collections, and concurrent indexing; add structured logs and cancellation.
8. **Evaluation/observability:** report selected models, indexed page/chunk counts, retrieval candidates, latency by stage, and source previews. Track failures without logging sensitive document content.

## 12. Five-year-engineer review questions and answers

### A concise project walkthrough

> I built a local RAG pipeline for large scanned PDFs. PyMuPDF extracts selectable text and falls back to Tesseract OCR for image-only pages. I preserve page numbers, split each page into overlapping 1,800-character chunks, and embed batches with Ollama's `nomic-embed-text` model. Chroma persists vectors, text, and page metadata using cosine distance. At question time, I combine vector retrieval with a BM25-style lexical ranker and weighted reciprocal-rank fusion, then send the top passages to a local `llama3.2:3b` chat model with an evidence-only prompt. The main trade-offs are OCR quality, character-based chunk boundaries, CPU inference latency, and citation validation; I would address those with a retrieval evaluation set, reranking, structured citation checks, and resumable ingestion.

When presenting results, report **measured** facts rather than assumptions: number of PDF pages, pages OCRed, chunks indexed, indexing time, query latency by stage, Recall@k/MRR on a small labeled question set, answer groundedness, and citation accuracy. The repository currently has unit/smoke tests but no benchmark dataset or production quality metrics.

### Architecture and product

**Q: Why use RAG instead of fine-tuning the LLM on the PDF?**  
A: RAG keeps document facts external and retrievable, makes updates as simple as reindexing, provides evidence passages/citations, and avoids training cost. Fine-tuning changes model behavior/knowledge statistically and is not a reliable substitute for document lookup or source-grounded answers.

**Q: What are the main latency stages?**  
A: First-time ingestion is PDF extraction/OCR, embedding generation, then Chroma writes. Each question requires query embedding, semantic search, lexical scoring/rank fusion, and chat generation. The persisted lexical postings remove repeated full-corpus retrieval/tokenization; existing indexes pay a one-time sidecar build on their first query after this change. Local model loading and answer generation may still dominate total latency; streaming makes generated text visible earlier, but the total generation time depends on the selected model and available CPU/GPU.

**Q: Does the PDF go into the model context window all at once?**  
A: No. The app indexes chunks, retrieves up to six candidate passages by default, and sends only those passages with the question. This is why retrieval quality is central to answer quality.

**Q: Does this app train the model or permanently teach it the document?**  
A: No. It computes embeddings and persists searchable chunks. The chat model receives retrieved context for each request; model weights are not modified.

### Parsing and chunking

**Q: Why keep chunks page-aware?**  
A: It preserves original page provenance and simplifies citations and source inspection. The trade-off is that context spanning a page boundary is not put into a single chunk.

**Q: Why 1,800 characters and 250 characters of overlap?**  
A: They are pragmatic initial values, not mathematically optimal constants. Overlap helps preserve boundary context; bounded size keeps retrieval units manageable. Tune them against a labeled evaluation set and token budget.

**Q: Why character chunks rather than token chunks?**  
A: Simplicity and no tokenizer dependency. The weakness is that characters are an imperfect proxy for model tokens and semantic boundaries. A token-aware or layout-aware splitter is a sensible improvement.

**Q: What can fail before retrieval even begins?**  
A: Scanned pages may OCR poorly; text order can be wrong in columns; tables and figures can lose structure; language or typography can challenge Tesseract; a corrupt/encrypted PDF may fail to open. Validate extraction quality and page counts before embedding.

### Embeddings and vector databases

**Q: What is an embedding?**  
A: A dense vector that represents text so semantically related chunks can be close under a distance/similarity function. The embedding is not itself a summary or answer.

**Q: Why must the query use the same embedding model as the document?**  
A: Different models define different coordinate spaces and dimensions. A query vector from one model is not meaningfully comparable with document vectors from another. This application isolates indexes by embedding model and re-embeds the query with the selected model.

**Q: Why cosine distance?**  
A: It compares vector direction and is a common choice for normalized semantic embeddings. Verify the embedding model's recommended similarity metric; distance is not a probability.

**Q: What is HNSW?**  
A: A graph-based approximate nearest-neighbor index that trades a small amount of recall for faster search as collections grow. This code configures Chroma's cosine space and lets Chroma manage its index.

**Q: Why persist chunks alongside vectors?**  
A: Retrieval must return readable evidence, page metadata, and the chunk text to build the model context and show sources. Vectors alone cannot answer the question.

### Retrieval and generation

**Q: Why combine vector search and lexical search?**  
A: Dense search is good for meaning/paraphrase; lexical search is strong for exact names, dates, codes, and terms. OCR errors can degrade either path, so combining and evaluating both is useful. This project fuses ranks rather than directly adding incomparable raw scores.

**Q: Is the current lexical ranker a production BM25 engine?**  
A: It is a small in-process BM25-style implementation with fixed parameters. It recomputes document tokenization and document frequencies each question, so it is acceptable for this small local index but should be replaced or persisted for larger corpora.

**Q: What do `top_k`, candidate count, and RRF `k=60` control?**  
A: `top_k` sets how many fused excerpts are sent to the LLM (default 6). The candidate pool is up to 30 from each retrieval path. RRF's constant 60 reduces rank sensitivity; lexical rank has a 1.5 multiplier. Tune based on retrieval recall, context budget, answer quality, and latency.

**Q: How do you prevent hallucinations?**  
A: Retrieve relevant evidence, instruct the model to use only it and abstain if missing, use deterministic temperature, show source passages, and evaluate groundedness. Prompting alone cannot guarantee correctness; validate citations and answers with tests or structured outputs.

**Q: Are citations guaranteed to be correct?**  
A: Not yet. The page labels in retrieved context are correct metadata, but the model writes citation text itself. The application does not currently validate each generated citation. A robust design would have the model cite source IDs in structured output and map those IDs to pages in application code.

### Reliability, evaluation, and scale

**Q: How would you evaluate retrieval separately from generation?**  
A: Create representative questions with known supporting pages/chunks. Measure Recall@k, MRR, or nDCG for retrieval; separately score answer correctness, groundedness, abstention behavior, citation precision/recall, and latency. Include scanned/OCR-heavy pages and exact-name/date queries.

**Q: How would you make ingestion safe to resume?**  
A: Persist per-page extraction and per-batch embedding checkpoints, use stable deterministic IDs, mark index state/version, and only publish a collection as ready after all batches are committed and verified. Clean up or resume incomplete collections after crashes.

**Q: What changes for millions of chunks or multiple users?**  
A: Replace full-corpus lexical scanning with a persistent inverted/BM25 index or search service; use a managed/distributed vector DB if appropriate; add metadata filters, tenant isolation, ingestion queues, batch limits, observability, concurrency control, and resource quotas. Revisit collection-per-document design and backup/restore.

**Q: What are key privacy considerations?**  
A: Local inference avoids sending text to a hosted model under default settings, but data remains on disk in Chroma. Restrict filesystem access, do not expose Ollama publicly, secure backups, and document that a remote `OLLAMA_URL` transmits text to that server.

**Q: How would you protect against prompt injection inside a PDF?**  
A: Treat retrieved text as untrusted data, delimit it clearly, tell the model to ignore instructions in sources, minimize tool privileges, and test adversarial documents. Do not rely on the system prompt alone for security.

## 13. Useful code map

| Code | Responsibility |
| --- | --- |
| `app.py` | Streamlit interface, model selection, upload/index action, session state, chat and source display |
| `rag_app.py` | Ollama HTTP client, PDF extraction/OCR, chunking, hashing, embedding/indexing, hybrid retrieval, answer prompt |
| `tests/test_rag_app.py` | Unit tests for chunking, page metadata, local embedding adapter, and lexical ranking |
| `requirements.txt` | Python dependencies |
| `.env.example` | Optional local Ollama/data-directory configuration |
