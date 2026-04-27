from __future__ import annotations

from typing import Any

import numpy as np

from ..config import Config
from ..embedder import CachedEmbedder, make_embedding_backend, resolve_embedding_model_name


class BenchmarkEmbedder:
    def __init__(self, config: Config, model_name: str | None = None) -> None:
        self.config = config
        explicit = (model_name or "").strip() or None
        self.model_name = resolve_embedding_model_name(config.embedding, explicit_model_name=explicit)
        self.cache_path = str(config.embedding.get("cache_path", ".cache/embeddings.sqlite"))
        self.batch_size = int(config.embedding.get("batch_size", 16))
        self._embedder: CachedEmbedder | None = None

    def _backend(self) -> CachedEmbedder:
        if self._embedder is None:
            backend = make_embedding_backend(self.config.embedding, model_name=self.model_name)
            self._embedder = CachedEmbedder(backend=backend, cache_path=self.cache_path, batch_size=self.batch_size)
        return self._embedder

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self._backend().embed_texts([query])[0], dtype=float)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=float)
        return np.asarray(self._backend().embed_texts(texts), dtype=float)
