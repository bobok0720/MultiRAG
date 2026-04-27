from __future__ import annotations

from kb_tree_profiler.embedder import CachedEmbedder, SentenceTransformersEmbedder, make_embedding_backend


def test_make_embedding_backend_bge() -> None:
    backend = make_embedding_backend({"model_name": "BAAI/bge-base-en-v1.5"})
    assert isinstance(backend, SentenceTransformersEmbedder)
    assert backend.model == "BAAI/bge-base-en-v1.5"


def test_cached_embedder_batches_requests(tmp_path) -> None:
    class _Backend:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def model_name(self) -> str:
            return "fake-backend"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(len(texts))
            return [[float(len(text))] for text in texts]

    backend = _Backend()
    embedder = CachedEmbedder(backend=backend, cache_path=str(tmp_path / "embeddings.sqlite"), batch_size=2)

    values = ["aa", "bbb", "c", "dddd", "eeeee"]
    vectors = embedder.embed_texts(values)
    assert len(vectors) == len(values)
    assert backend.calls == [2, 2, 1]

    _ = embedder.embed_texts(values)
    assert backend.calls == [2, 2, 1]
