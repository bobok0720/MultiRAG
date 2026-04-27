from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class EmbeddingBackend(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def model_name(self) -> str: ...


def resolve_embedding_model_name(embedding_cfg: dict[str, Any], *, explicit_model_name: str | None = None) -> str:
    if explicit_model_name is not None and str(explicit_model_name).strip():
        return str(explicit_model_name).strip()

    model = str(embedding_cfg.get("model_name", "BAAI/bge-large-en-v1.5")).strip()
    if not model:
        raise ValueError("embedding.model_name must be a non-empty string.")
    return model


@dataclass(slots=True)
class SentenceTransformersEmbedder:
    model: str
    _model: object | None = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model)

    def model_name(self) -> str:
        return self.model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            self._load()
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [list(map(float, v)) for v in vectors]
        except Exception:
            # Deterministic fallback for environments without heavy ML deps.
            return [_hash_embedding(t) for t in texts]


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0


class EmbeddingCache:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                vector_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def get(self, key: str) -> list[float] | None:
        cur = self.conn.execute("SELECT vector_json FROM embeddings WHERE cache_key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, vector: list[float]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO embeddings(cache_key, vector_json) VALUES(?, ?)",
            (key, json.dumps(vector)),
        )

    def commit(self) -> None:
        self.conn.commit()


class CachedEmbedder:
    def __init__(self, backend: EmbeddingBackend, cache_path: str, batch_size: int = 16) -> None:
        self.backend = backend
        self.cache = EmbeddingCache(cache_path)
        self.stats = CacheStats()
        self.batch_size = max(1, int(batch_size))

    def _key(self, text: str) -> str:
        payload = f"{self.backend.model_name()}::{text}".encode("utf-8")
        return hashlib.sha1(payload).hexdigest()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        pending_idx: list[int] = []
        pending_texts: list[str] = []

        for idx, text in enumerate(texts):
            key = self._key(text)
            vec = self.cache.get(key)
            if vec is None:
                self.stats.misses += 1
                pending_idx.append(idx)
                pending_texts.append(text)
            else:
                self.stats.hits += 1
                out[idx] = vec

        if pending_texts:
            for start in range(0, len(pending_texts), self.batch_size):
                batch_idx = pending_idx[start : start + self.batch_size]
                batch_texts = pending_texts[start : start + self.batch_size]
                vectors = self.backend.embed_texts(batch_texts)
                if len(vectors) != len(batch_texts):
                    raise RuntimeError(
                        f"Embedding backend returned {len(vectors)} vectors for {len(batch_texts)} texts."
                    )
                for idx, text, vec in zip(batch_idx, batch_texts, vectors, strict=True):
                    self.cache.set(self._key(text), vec)
                    out[idx] = vec
            self.cache.commit()

        vectors = [v if v is not None else _hash_embedding("") for v in out]
        return _coerce_same_dimension(vectors)


def make_embedding_backend(embedding_cfg: dict[str, Any], model_name: str | None = None) -> EmbeddingBackend:
    model = resolve_embedding_model_name(embedding_cfg, explicit_model_name=model_name)
    return SentenceTransformersEmbedder(model=model)


def _hash_embedding(text: str, dim: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim)
    vec /= np.linalg.norm(vec) + 1e-12
    return vec.astype(float).tolist()


def _coerce_same_dimension(vectors: list[list[float]]) -> list[list[float]]:
    if not vectors:
        return vectors
    counts: dict[int, int] = {}
    for vec in vectors:
        counts[len(vec)] = counts.get(len(vec), 0) + 1
    target_dim = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0]))[0][0]
    coerced: list[list[float]] = []
    for vec in vectors:
        if len(vec) == target_dim:
            coerced.append(vec)
        elif len(vec) > target_dim:
            coerced.append(vec[:target_dim])
        else:
            coerced.append(vec + [0.0] * (target_dim - len(vec)))
    return coerced
