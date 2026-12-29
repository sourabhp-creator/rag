import pytest

from rag_app import (
    _bm25_scores,
    _build_lexical_index,
    _embed_texts,
    _get_lexical_index,
    _score_lexical_index,
    OllamaClient,
    chunk_text,
    make_chunks,
)


def test_chunk_text_returns_empty_for_blank_input():
    assert chunk_text("  \n ") == []


def test_chunk_text_covers_text_with_overlap():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text(text, chunk_size=18, overlap=5)

    assert len(chunks) > 1
    assert chunks[0].startswith("one")
    assert chunks[-1].endswith("ten")
    assert all(len(chunk) <= 18 for chunk in chunks)
    assert "four" in " ".join(chunks)


def test_chunk_text_rejects_invalid_sizes():
    with pytest.raises(ValueError):
        chunk_text("content", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("content", chunk_size=10, overlap=10)


def test_make_chunks_keeps_page_numbers_and_per_page_indexes():
    chunks = make_chunks([(2, "alpha beta"), (7, "gamma delta")], chunk_size=100, overlap=10)

    assert [(chunk.page, chunk.index) for chunk in chunks] == [(2, 0), (7, 0)]
    assert [chunk.text for chunk in chunks] == ["alpha beta", "gamma delta"]


def test_embed_texts_uses_local_ollama_vectors():
    class FakeOllamaClient:
        def embed(self, texts, model):
            assert texts == ["first", "second"]
            assert model == "test-embedding-model"
            return [[0.1, 0.2], [0.3, 0.4]]

    vectors = _embed_texts(FakeOllamaClient(), ["first", "second"], "test-embedding-model")

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_embed_texts_rejects_mismatched_vector_count():
    class WrongCountClient:
        def embed(self, texts, model):
            return [[0.1, 0.2]]

    with pytest.raises(ValueError, match="returned 1 vectors for 2 texts"):
        _embed_texts(WrongCountClient(), ["first", "second"], "test-embedding-model")


def test_bm25_retrieval_prioritizes_exact_names():
    documents = [
        "The battle involved Man Singh and several armies.",
        "Akbar was a Mughal emperor who ruled from 1556 to 1605.",
        "A chapter about the Mughal empire and its administration.",
    ]

    scores = _bm25_scores("Who was Akbar?", documents)

    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_lexical_index_scores_matching_documents_without_scanning_nonmatches():
    index = _build_lexical_index(
        [
            ("akbar", 12, "Akbar was a Mughal emperor."),
            ("singh", 24, "Man Singh led several armies."),
            ("empire", 35, "The empire had a complex administration."),
        ]
    )

    scores = _score_lexical_index("Akbar", index)

    assert list(scores) == ["akbar"]
    assert scores["akbar"] > 0
    assert index.documents[index.id_to_position["akbar"]].page == 12


def test_legacy_collection_builds_persistent_lexical_index_once(tmp_path):
    class FakeCollection:
        get_calls = 0

        def get(self, include):
            self.get_calls += 1
            assert include == ["documents", "metadatas"]
            return {
                "ids": ["page_2", "page_8"],
                "documents": ["Akbar ruled the empire.", "A chapter on trade."],
                "metadatas": [{"page": 2}, {"page": 8}],
            }

    collection = FakeCollection()

    first_index = _get_lexical_index(collection, tmp_path, "pdf_test")
    second_index = _get_lexical_index(collection, tmp_path, "pdf_test")

    assert collection.get_calls == 1
    assert first_index is second_index
    assert first_index.documents[0].page == 2
    assert (tmp_path / "lexical" / "pdf_test.json").exists()


def test_ollama_chat_streams_response_fragments(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def raise_for_status(self):
            pass

        def iter_lines(self, decode_unicode):
            assert decode_unicode is True
            return [
                b'{"message":{"content":"Hello"}}',
                b'{"message":{"content":" there."}}',
                b'{"done":true}',
            ]

    def fake_post(url, **kwargs):
        assert url.endswith("/api/chat")
        assert kwargs["json"]["stream"] is True
        assert kwargs["stream"] is True
        return FakeResponse()

    monkeypatch.setattr("rag_app.requests.post", fake_post)
    fragments = []

    answer = OllamaClient().chat([], "test-model", on_chunk=fragments.append)

    assert answer == "Hello there."
    assert fragments == ["Hello", " there."]
