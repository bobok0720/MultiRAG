from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..schemas import Chunk, Node


@dataclass(slots=True)
class KnowledgeBase:
    kb_id: str
    source_path: str
    dataset_name: str
    run_id: str = ""
    build_scope: str = "document"
    source_format: str = "files"
    glob_patterns: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BenchmarkQuery:
    qid: str
    question: str
    gold_kb_id: str
    answers: Any = None
    ground_truth: str = ""
    relevant_kb_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RankedKB:
    kb_id: str
    score: float


@dataclass(slots=True)
class RouteResult:
    qid: str
    ranked_kbs: list[RankedKB]
    system: str
    gold_kb_id: str
    relevant_kb_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunkResult:
    chunk_id: str
    kb_id: str
    score: float
    snippet: str
    section: str
    doc_title: str
    run_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrieveResult:
    qid: str
    kb_id: str
    system: str
    routed_kbs: list[RankedKB]
    ranked_chunks: list[RetrievedChunkResult]
    branch_node_ids: list[str] = field(default_factory=list)
    document_scores: list[RankedKB] = field(default_factory=list)
    gold_kb_id: str = ""
    relevant_kb_ids: list[str] = field(default_factory=list)
    search_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BuildManifestEntry:
    kb_id: str
    dataset_name: str
    source_path: str
    run_id: str
    artifact_dir: str
    build_scope: str = "document"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BuildManifest:
    dataset_name: str
    manifest_path: str
    entries: list[BuildManifestEntry]


@dataclass(slots=True)
class KBArtifacts:
    entry: BuildManifestEntry
    nodes: list[Node]
    chunks: list[Chunk]
    node_by_id: dict[str, Node]
    chunk_by_id: dict[str, Chunk]
    root_node_id: str
    descendant_chunk_ids: dict[str, list[str]]
    doc_ids: list[str] = field(default_factory=list)
    doc_texts: list[str] = field(default_factory=list)
    doc_chunk_ids: dict[str, list[str]] = field(default_factory=dict)
    doc_term_freqs: list[dict[str, int]] = field(default_factory=list)
    doc_lengths: list[int] = field(default_factory=list)
    doc_idf: dict[str, float] = field(default_factory=dict)
    avg_doc_length: float = 0.0
    node_cluster_representation_vectors: np.ndarray | None = None
    chunk_embeddings: np.ndarray | None = None
    doc_embeddings: np.ndarray | None = None
    node_keyword_token_sets: list[set[str]] = field(default_factory=list)
    descendant_doc_ids: dict[str, list[str]] = field(default_factory=dict)


@dataclass(slots=True)
class DatasetBundle:
    dataset_name: str
    kbs: list[KnowledgeBase]
    queries: list[BenchmarkQuery]
